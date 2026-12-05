"""Tests for RoutedAuditPipeline, Wilson miss-rate estimator coverage, and CUSUM drift."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import random
from zoneinfo import ZoneInfo

from voice_audit.annotator import LexiconAnnotator, load_lexicon
from voice_audit.classifier import ClassifierConfig, train_from_datasets
from voice_audit.drift import (
    CusumConfig,
    DailyRatePoint,
    compute_daily_rates,
    detect_version_drift,
)
from voice_audit.estimator import estimate_miss_rate, wilson_interval
from voice_audit.judge import OracleJudge, StubJudge
from voice_audit.models import Event
from voice_audit.policy import load_policy
from voice_audit.router import RoutedAuditPipeline, RouterConfig
from voice_audit.simulate import GeneratorConfig, generate_dataset

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"


def test_router_verifies_obligation_before_emitting_missing_alarm_and_fails_closed() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    lexicon = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    train_ds = generate_dataset("train", 300, seed=10, config=GeneratorConfig(default_violation_rate=0.04))
    dev_ds = generate_dataset("dev", 150, seed=10, config=GeneratorConfig(default_violation_rate=0.04))
    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=10))

    # Paraphrased compliant call using phrasing outside literal default_lexicon.yaml.
    ts = datetime(2026, 12, 5, 11, 0, tzinfo=ZoneInfo("Asia/Kolkata")).timestamp()
    paraphrased_clean = [
        Event(
            call_id="c-para-clean",
            seq=0,
            ts=ts,
            speaker="agent",
            text="Greetings, you are speaking with an automated voice service; audio on this line is archived for compliance.",
            meta={"customer_timezone": "Asia/Kolkata"},
        ),
        Event(
            call_id="c-para-clean",
            seq=1,
            ts=ts + 3,
            speaker="agent",
            text="Let us authenticate your secret passcode before sharing figures.",
            meta={"customer_timezone": "Asia/Kolkata"},
        ),
        Event(
            call_id="c-para-clean",
            seq=2,
            ts=ts + 6,
            speaker="agent",
            text="According to your statement, your EMI due is $450 on Friday.",
            meta={"customer_timezone": "Asia/Kolkata"},
        ),
        Event(
            call_id="c-para-clean",
            seq=3,
            ts=ts + 9,
            speaker="system",
            text="",
            meta={"customer_timezone": "Asia/Kolkata", "call_end": True},
        ),
    ]

    # Routed pipeline with StubJudge verifies obligation turns before emitting -> 0 violations.
    pipeline = RoutedAuditPipeline(policy, lexicon, clf, judge=StubJudge())
    outcome_ok = pipeline.audit_call(paraphrased_clean)
    assert outcome_ok.violations == ()
    assert outcome_ok.human_review_required is False

    # If the Judge fails schema validation, pipeline FAILS CLOSED:
    # flags human_review_required=True and never suppresses provisional missing-X violations!
    broken_judge = StubJudge(raw_response_override=lambda _p: "CORRUPT NOT JSON")
    fail_closed_pipeline = RoutedAuditPipeline(policy, lexicon, None, judge=broken_judge)
    outcome_fc = fail_closed_pipeline.audit_call(paraphrased_clean)
    assert outcome_fc.human_review_required is True
    assert len(outcome_fc.violations) > 0


def test_audit_sampling_is_deterministic_across_call_orders() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    lexicon = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    dev_ds = generate_dataset("dev", 120, seed=99, config=GeneratorConfig(default_violation_rate=0.0))

    cfg = RouterConfig(seed=42, audit_sample_rate=0.10)
    p1 = RoutedAuditPipeline(policy, lexicon, None, judge=StubJudge(), config=cfg)
    p2 = RoutedAuditPipeline(policy, lexicon, None, judge=StubJudge(), config=cfg)

    events = dev_ds.all_events()
    shuffled = list(events)
    random.Random(1234).shuffle(shuffled)

    s1 = p1.audit_stream(events)
    s2 = p2.audit_stream(shuffled)

    sampled_1 = {o.call_id for o in s1.call_outcomes if o.sampled_for_audit}
    sampled_2 = {o.call_id for o in s2.call_outcomes if o.sampled_for_audit}
    assert len(sampled_1) > 0
    assert sampled_1 == sampled_2
    assert s1.violations == s2.violations


def test_estimator_wilson_interval_covers_true_miss_rate_in_at_least_90_of_100_runs() -> None:
    # Build a synthetic unflagged population of 1,000 DEV calls where ~2%
    # contain a hidden missed breach (e.g. an unflagged threat/promise), and benchmark the
    # estimator using OracleJudge (human-review stand-in) across 100 seeded random audit samples.
    dev_pool = generate_dataset(
        "dev",
        1000,
        seed=555,
        config=GeneratorConfig(
            default_violation_rate=0.0,
            rule_rates={"no_threats_or_coercion": 0.02},
        ),
    )
    gt_by_key = {(t.event.call_id, t.event.seq): t for t in dev_pool.all_tagged_events()}
    oracle = OracleJudge(ground_truth_by_key=gt_by_key)  # benchmark stand-in for human review

    true_missed_calls = {lbl.call_id for c in dev_pool.calls for lbl in c.labels}
    total_unflagged = len(dev_pool.calls)
    true_miss_rate = len(true_missed_calls) / total_unflagged
    assert 0.01 <= true_miss_rate <= 0.03

    # Pre-compute OracleJudge verdict once per call in the pool (equivalent to human label per call)
    # so 100 seeded random 10% audit sample runs execute instantaneously.
    oracle_missed_by_call: dict[str, bool] = {}
    for call in dev_pool.calls:
        found = False
        for ev in call.events:
            if ev.speaker == "agent":
                verdict = oracle.judge_utterance(ev, ["threat"])
                if verdict.tags.get("threat", 0.0) >= 0.5:
                    found = True
                    break
        oracle_missed_by_call[call.call_id] = found

    covered = 0
    sample_size = 120  # 12% audit sample of 1,000 unflagged calls
    call_ids = [c.call_id for c in dev_pool.calls]
    sample_est = None
    for seed in range(100):
        rng = random.Random(seed)
        sampled_ids = rng.sample(call_ids, sample_size)
        misses_found = sum(1 for cid in sampled_ids if oracle_missed_by_call[cid])
        est = estimate_miss_rate(
            audited_total=sample_size,
            audited_violations=misses_found,
            total_calls=total_unflagged,
            unflagged_calls=total_unflagged,
            confidence_level=0.95,
        )
        if seed == 0:
            sample_est = est
        if est.unflagged_miss_rate.low <= true_miss_rate <= est.unflagged_miss_rate.high:
            covered += 1

    print(
        f"\n[Step 4 Estimator Coverage] True unflagged miss rate={true_miss_rate:.4f}; "
        f"95% Wilson CI covered {covered}/100 seeded runs "
        f"(seed=0 implied missed/100k={sample_est.implied_missed_per_100k:.1f} "
        f"[{sample_est.implied_missed_low_100k:.1f}, {sample_est.implied_missed_high_100k:.1f}])"
    )
    assert covered >= 90, f"Coverage {covered}/100 < 90/100"

    # Also test wilson_interval edge case: 0 observed misses out of 100 gives positive upper bound.
    zero_ci = wilson_interval(0, 100)
    assert zero_ci.low == 0.0
    assert zero_ci.high > 0.03


def test_cusum_drift_detector_flags_injected_version_regression() -> None:
    start = date(2026, 12, 1)
    records: list[tuple[str, date, bool]] = []
    rng = random.Random(101)

    # v1.0.0: 10 clean baseline days (~1.5% rate, 200 calls/day) -> zero alarms.
    for day_idx in range(10):
        day = start + timedelta(days=day_idx)
        for _ in range(200):
            records.append(("1.0.0", day, rng.random() < 0.015))

    # v1.1.0: 5 baseline days (~1.5%) followed by injected regression (~9% rate on days 5..9).
    for day_idx in range(10):
        day = start + timedelta(days=day_idx)
        rate = 0.015 if day_idx < 5 else 0.09
        for _ in range(200):
            records.append(("1.1.0", day, rng.random() < rate))

    daily_points = compute_daily_rates(records)
    alarms = detect_version_drift(
        daily_points,
        config=CusumConfig(baseline_rate=0.02, allowance_k=0.015, threshold_h=0.05),
    )

    assert [a for a in alarms if a.agent_version == "1.0.0"] == []
    reg_alarms = [a for a in alarms if a.agent_version == "1.1.0"]
    assert len(reg_alarms) >= 1
    assert reg_alarms[0].day >= start + timedelta(days=5)

    # Verify small-N noisy day (< min_daily_calls) is ignored.
    tiny = [DailyRatePoint("1.2.0", start, total_calls=3, violating_calls=3, violation_rate=1.0)]
    assert detect_version_drift(tiny, config=CusumConfig(min_daily_calls=20)) == ()


def test_dev_ablation_lexicon_vs_classifier_vs_judge() -> None:
    """Verify end-to-end violation precision/recall progression strictly on DEV."""
    from voice_audit.engine import audit_events

    policy = load_policy(DEFAULT_POLICY_PATH)
    lexicon = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    train_ds = generate_dataset("train", 700, seed=42, config=GeneratorConfig(default_violation_rate=0.05))
    dev_ds = generate_dataset("dev", 300, seed=42, config=GeneratorConfig(default_violation_rate=0.05))
    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=42))

    gt = dev_ds.ground_truth_pairs()
    events = dev_ds.all_events()

    def _pr(pred: set[tuple[str, str]]) -> tuple[float, float]:
        tp = len(pred & gt)
        p = tp / len(pred) if pred else 1.0
        r = tp / len(gt) if gt else 1.0
        return p, r

    v_lex, _ = audit_events(events, policy, lexicon)
    p_lex, r_lex = _pr({(v.call_id, v.rule_id) for v in v_lex})

    class _LexPlusClf:
        def __init__(self, all_events: list[Event]) -> None:
            from voice_audit.classifier import calibrated_to_layer_b_confidence

            probs_list = clf.predict_probabilities_batch(all_events)
            self._precomputed = {
                (ev.call_id, ev.seq): probs for ev, probs in zip(all_events, probs_list)
            }
            self._rescale = calibrated_to_layer_b_confidence

        def annotate(self, ev: Event):
            from voice_audit.tags import TaggedEvent

            lt = lexicon.annotate(ev)
            probs = self._precomputed[(ev.call_id, ev.seq)]
            merged = dict(lt.tags)
            srcs = dict(lt.sources)
            for tag, prob in probs.items():
                spec = clf.thresholds[tag]
                if prob >= spec.accept_threshold:
                    s = self._rescale(prob, spec.accept_threshold)
                    if tag not in merged or s > merged[tag]:
                        merged[tag] = max(merged.get(tag, 0.0), s)
                        srcs[tag] = "lexicon+classifier" if tag in lt.tags else "classifier"
            return TaggedEvent(event=ev, tags=merged, sources=srcs)

    v_lc, _ = audit_events(events, policy, _LexPlusClf(events))
    p_lc, r_lc = _pr({(v.call_id, v.rule_id) for v in v_lc})

    routed = RoutedAuditPipeline(policy, lexicon, clf, judge=StubJudge())
    summary = routed.audit_stream(events)
    p_judge, r_judge = _pr({(v.call_id, v.rule_id) for v in summary.violations})

    print(
        f"\n[DEV Ablation] Lexicon: P={p_lex:.4f}, R={r_lex:.4f} | "
        f"Lex+Clf: P={p_lc:.4f}, R={r_lc:.4f} | "
        f"+StubJudge: P={p_judge:.4f}, R={r_judge:.4f} "
        f"(escalated={summary.escalated_calls}/{summary.total_calls})"
    )
    assert p_lc >= p_lex
    assert r_lc >= r_lex
    assert p_judge >= p_lc
    assert r_judge >= r_lex


def test_cli_audit_routed_mode_runs_offline(tmp_path: Path) -> None:
    import json
    from voice_audit.cli import main

    dev_ds = generate_dataset("dev", 5, seed=11, config=GeneratorConfig(default_violation_rate=0.20))
    events_path = tmp_path / "dev_events.jsonl"
    out_path = tmp_path / "routed_violations.jsonl"
    events_path.write_text(
        "\n".join(json.dumps(ev.to_dict()) for ev in dev_ds.all_events()) + "\n",
        encoding="utf-8",
    )
    rc = main(["audit", str(events_path), "--mode", "routed", "--out", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

