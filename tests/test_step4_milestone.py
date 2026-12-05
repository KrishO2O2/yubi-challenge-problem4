"""Step 4 held-out TEST milestone evaluation against Step 3 baseline with Wilson CIs."""

from __future__ import annotations

from pathlib import Path

from voice_audit.annotator import LexiconAnnotator, load_lexicon
from voice_audit.classifier import (
    ClassifierConfig,
    calibrated_to_layer_b_confidence,
    train_from_datasets,
)
from voice_audit.engine import audit_events
from voice_audit.estimator import wilson_interval
from voice_audit.judge import StubJudge
from voice_audit.models import Event
from voice_audit.policy import load_policy
from voice_audit.router import RoutedAuditPipeline, RouterConfig
from voice_audit.simulate import GeneratorConfig, generate_dataset
from voice_audit.tags import TaggedEvent

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"


def _violation_metrics_with_ci(
    predicted: set[tuple[str, str]], ground_truth: set[tuple[str, str]]
) -> tuple[tuple[float, float, float], tuple[float, float, float], int]:
    tp = len(predicted & ground_truth)
    p_ci = wilson_interval(tp, len(predicted), confidence_level=0.95)
    r_ci = wilson_interval(tp, len(ground_truth), confidence_level=0.95)
    return (p_ci.point, p_ci.low, p_ci.high), (r_ci.point, r_ci.low, r_ci.high), tp


def test_step4_heldout_test_milestone_beats_step3_baseline() -> None:
    """Single frozen milestone check on TEST: lexicon vs lexicon+classifier vs +StubJudge."""
    policy = load_policy(DEFAULT_POLICY_PATH)
    lexicon = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))

    # Train strictly on TRAIN, tune thresholds strictly on DEV.
    train_ds = generate_dataset(
        "train", 700, seed=42, config=GeneratorConfig(default_violation_rate=0.05)
    )
    dev_ds = generate_dataset(
        "dev", 300, seed=42, config=GeneratorConfig(default_violation_rate=0.05)
    )
    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=42))

    # Held-out TEST dataset matching Step 3 acceptance baseline (300 calls, seed=2026).
    test_ds = generate_dataset(
        "test", 300, seed=2026, config=GeneratorConfig(default_violation_rate=0.05)
    )
    events = test_ds.all_events()
    gt = test_ds.ground_truth_pairs()

    # 1. Lexicon-only
    v_lex, _ = audit_events(events, policy, lexicon, num_shards=1)
    p_lex, r_lex, tp_lex = _violation_metrics_with_ci(
        {(v.call_id, v.rule_id) for v in v_lex}, gt
    )

    # 2. Lexicon + Classifier
    probs_list = clf.predict_probabilities_batch(events)
    precomputed = {(ev.call_id, ev.seq): p for ev, p in zip(events, probs_list)}

    class _LexPlusClf:
        def annotate(self, ev: Event) -> TaggedEvent:
            lt = lexicon.annotate(ev)
            merged = dict(lt.tags)
            srcs = dict(lt.sources)
            for tag, prob in precomputed[(ev.call_id, ev.seq)].items():
                spec = clf.thresholds[tag]
                if prob >= spec.accept_threshold:
                    score = calibrated_to_layer_b_confidence(prob, spec.accept_threshold)
                    if tag not in merged or score > merged[tag]:
                        merged[tag] = max(merged.get(tag, 0.0), score)
                        srcs[tag] = "lexicon+classifier" if tag in lt.tags else "classifier"
            return TaggedEvent(event=ev, tags=merged, sources=srcs)

    v_lc, _ = audit_events(events, policy, _LexPlusClf(), num_shards=1)
    p_lc, r_lc, tp_lc = _violation_metrics_with_ci(
        {(v.call_id, v.rule_id) for v in v_lc}, gt
    )

    # 3. Lexicon + Classifier + StubJudge (RoutedAuditPipeline)
    routed = RoutedAuditPipeline(
        policy,
        lexicon,
        clf,
        judge=StubJudge(),
        config=RouterConfig(seed=42, audit_sample_rate=0.01),
    )
    summary = routed.audit_stream(events)
    p_j, r_j, tp_j = _violation_metrics_with_ci(
        {(v.call_id, v.rule_id) for v in summary.violations}, gt
    )

    print(
        "\n[Step 4 Held-Out TEST Milestone Results]"
        f"\n  Step 3 Baseline   : P=0.1628, R=0.3758 (tp=56/{len(gt)})"
        f"\n  1. Lexicon-only   : P={p_lex[0]:.4f} [{p_lex[1]:.4f}, {p_lex[2]:.4f}], "
        f"R={r_lex[0]:.4f} [{r_lex[1]:.4f}, {r_lex[2]:.4f}] (tp={tp_lex}/{len(gt)})"
        f"\n  2. Lex+Classifier : P={p_lc[0]:.4f} [{p_lc[1]:.4f}, {p_lc[2]:.4f}], "
        f"R={r_lc[0]:.4f} [{r_lc[1]:.4f}, {r_lc[2]:.4f}] (tp={tp_lc}/{len(gt)})"
        f"\n  3. +StubJudge     : P={p_j[0]:.4f} [{p_j[1]:.4f}, {p_j[2]:.4f}], "
        f"R={r_j[0]:.4f} [{r_j[1]:.4f}, {r_j[2]:.4f}] (tp={tp_j}/{len(gt)}, "
        f"escalated={summary.escalated_calls}/{summary.total_calls}, "
        f"audited_unflagged={summary.miss_rate_estimate.audited_unflagged_calls})"
    )

    # Must strictly beat Step 3 baseline on held-out TEST!
    assert p_j[0] > 0.1628
    assert r_j[0] > 0.3758
    assert p_lc[0] > p_lex[0]
