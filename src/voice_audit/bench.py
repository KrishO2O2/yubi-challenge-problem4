"""Day-scale (100k-call) benchmark and sample (10k-call) HTML report runner.

Invariant: All benchmark numbers are measured directly from live deterministic execution
using perf_counter_ns, tracemalloc, and OS peak RSS (zero synthetic or extrapolated
numbers); OracleJudge-based miss-rate audit metrics are explicitly labeled as
'oracle stand-in, not human review'.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import multiprocessing
import os
import platform
import random
import resource
import subprocess
import sys
import time
import tracemalloc
from zoneinfo import ZoneInfo

import numpy as np

from voice_audit.annotator import LexiconAnnotator, load_lexicon
from voice_audit.classifier import (
    ALL_INTENT_TAGS,
    CalibratedIntentClassifier,
    ClassifierConfig,
    calibrated_to_layer_b_confidence,
    train_from_datasets,
)
from voice_audit.drift import (
    CusumConfig,
    DailyRatePoint,
    compute_daily_rates,
    daily_records_from_events,
    detect_version_drift,
)
from voice_audit.engine import (
    AuditEngine,
    EngineConfig,
    _policy_to_dict,
    _worker_audit_shard,
    audit_events,
)
from voice_audit.estimator import WilsonInterval, estimate_miss_rate, wilson_interval
from voice_audit.judge import OracleJudge, StubJudge
from voice_audit.models import Event, Violation
from voice_audit.policy import Policy, load_policy
from voice_audit.report import ReportData, build_report_data, compute_latency_summary, write_report_html
from voice_audit.router import RoutedAuditPipeline, RouterConfig
from voice_audit.simulate import GeneratorConfig, SimulatedCall, SimulatedDataset, generate_call, generate_dataset
from voice_audit.tags import TaggedEvent


def _resolve_cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except OSError:
            pass
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) over n_bins equal-width bins in [0, 1]."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _precision_recall_f1_wilson(
    tp: int, pred_total: int, gt_total: int
) -> tuple[WilsonInterval, WilsonInterval, float]:
    p_ci = wilson_interval(tp, pred_total)
    r_ci = wilson_interval(tp, gt_total)
    denom = p_ci.point + r_ci.point
    f1 = (2.0 * p_ci.point * r_ci.point / denom) if denom > 0.0 else 0.0
    return p_ci, r_ci, f1


def _build_multi_day_sample_calls(
    num_calls: int,
    *,
    seed: int = 42,
    base_rate: float = 0.015,
) -> tuple[list[Event], list[SimulatedCall]]:
    """Build deterministic multi-day sample calls with agent_version 2.0.0 and 2.1.0 drift."""
    rng = random.Random(f"sample:{seed}")
    day0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    cfg_clean = GeneratorConfig(default_violation_rate=base_rate)
    cfg_reg = GeneratorConfig(
        default_violation_rate=base_rate,
        rule_rates={
            "ai_disclosure_within_2_turns": 0.05,
            "no_unauthorized_promises": 0.04,
        },
    )

    all_events: list[Event] = []
    calls: list[SimulatedCall] = []
    for idx in range(num_calls):
        day_idx = idx % 6
        ver = "2.0.0" if idx % 2 == 0 else "2.1.0"
        cfg = cfg_reg if (ver == "2.1.0" and day_idx >= 3) else cfg_clean
        call = generate_call(
            call_id=f"sample-call-{idx:05d}",
            split="dev" if idx % 3 else "train",
            rng=rng,
            config=cfg,
        )
        day_shift = day_idx * 86400.0
        shifted_evs = []
        for ev in call.events:
            meta = dict(ev.meta)
            meta["agent_version"] = ver
            shifted_evs.append(
                Event(
                    call_id=ev.call_id,
                    seq=ev.seq,
                    ts=ev.ts + day_shift,
                    speaker=ev.speaker,
                    text=ev.text,
                    meta=meta,
                )
            )
        shifted_call = SimulatedCall(
            call_id=call.call_id,
            split=call.split,
            family_id=call.family_id,
            events=tuple(shifted_evs),
            tagged_events=call.tagged_events,
            labels=call.labels,
        )
        calls.append(shifted_call)
        all_events.extend(shifted_evs)
    return all_events, calls


def run_sample_profile(
    *,
    policy_path: str | Path = "policies/default_policy.yaml",
    lexicon_path: str | Path = "policies/default_lexicon.yaml",
    output_html: str | Path = "out/report.html",
    num_calls: int = 10_000,
    seed: int = 42,
) -> ReportData:
    """Run the offline ~10,000-call sample profile and write self-contained out/report.html."""
    t_start = time.perf_counter()
    policy = load_policy(policy_path)
    lexicon = LexiconAnnotator(load_lexicon(lexicon_path))

    # Train calibrated classifier strictly on TRAIN + tune thresholds strictly on DEV.
    train_ds = generate_dataset(
        "train", 700, seed=seed, config=GeneratorConfig(default_violation_rate=0.05)
    )
    dev_ds = generate_dataset(
        "dev", 300, seed=seed, config=GeneratorConfig(default_violation_rate=0.05)
    )
    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=seed))

    events, _calls = _build_multi_day_sample_calls(num_calls, seed=seed, base_rate=0.015)

    # Measure per-event Layer B + lexicon processing latency via perf_counter_ns.
    engine = AuditEngine(policy, lexicon)
    latencies_ns: list[int] = []
    for ev in events:
        t_ev0 = time.perf_counter_ns()
        engine.process_event(ev)
        latencies_ns.append(time.perf_counter_ns() - t_ev0)
    engine.flush()

    # Run full routed pipeline (Lexicon + Classifier + StubJudge + 1% audit sample + CUSUM drift).
    routed = RoutedAuditPipeline(
        policy,
        lexicon,
        clf,
        judge=StubJudge(),
        config=RouterConfig(
            seed=seed,
            audit_sample_rate=0.01,
            cusum=CusumConfig(baseline_rate=0.06, allowance_k=0.02, threshold_h=0.05),
        ),
    )
    summary = routed.audit_stream(events)
    elapsed = time.perf_counter() - t_start

    violated_cids = {v.call_id for v in summary.violations}
    daily_recs = daily_records_from_events(events, violated_cids)
    daily_points = compute_daily_rates(daily_recs)

    report_data = build_report_data(
        title=f"Voice Agent Compliance Audit Report ({num_calls:,} Sample Calls)",
        policy=policy,
        events=events,
        violations=summary.violations,
        escalated_calls=summary.escalated_calls,
        human_review_calls=summary.human_review_calls,
        elapsed_seconds=elapsed,
        miss_rate=summary.miss_rate_estimate,
        daily_points=daily_points,
        drift_alarms=summary.drift_alarms,
        latencies_ns=latencies_ns,
    )
    out_path = write_report_html(report_data, output_html)
    print(
        f"Sample run complete: calls={report_data.total_calls:,}, "
        f"events={report_data.total_events:,}, violations={report_data.total_violations}, "
        f"elapsed={elapsed:.2f}s ({report_data.events_per_sec:,.0f} ev/s), "
        f"p50={report_data.latency.p50_us:.1f}us, p95={report_data.latency.p95_us:.1f}us, "
        f"p99={report_data.latency.p99_us:.1f}us, report={out_path}"
    )
    return report_data


def _benchmark_sharding_workers(
    events: Sequence[Event],
    policy: Policy,
    lexicon: LexiconAnnotator,
    num_workers: int,
) -> tuple[float, int]:
    t0 = time.perf_counter()
    if num_workers == 1:
        # Measure explicit 1-worker spawned process IPC/serialization overhead.
        buckets = [[ev.to_dict() for ev in events]]
        policy_dict = _policy_to_dict(policy)
        cfg = EngineConfig()
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx) as pool:
            fut = pool.submit(_worker_audit_shard, buckets[0], policy_dict, lexicon, cfg)
            _v, _s = fut.result()
    else:
        _v, _s = audit_events(events, policy, lexicon, num_shards=num_workers)
    elapsed = time.perf_counter() - t0
    return elapsed, len(events)


def run_benchmark(
    *,
    policy_path: str | Path = "policies/default_policy.yaml",
    lexicon_path: str | Path = "policies/default_lexicon.yaml",
    num_calls: int = 100_000,
    seed: int = 42,
    base_rate: float = 0.015,
) -> dict[str, object]:
    """Run the 100,000-call day-scale benchmark and print all empirical metrics."""
    policy = load_policy(policy_path)
    lexicon = LexiconAnnotator(load_lexicon(lexicon_path))

    # 1. Print environment parameters first
    cpu_model = _resolve_cpu_model()
    cpu_cores = os.cpu_count() or 1
    py_ver = platform.python_version()
    os_plat = platform.platform()

    train_calls = 700
    dev_calls = 300
    test_eval_calls = 1_000

    print("=== Environment & Workload Parameters ===")
    print(f"CPU Model        : {cpu_model}")
    print(f"CPU Cores        : {cpu_cores}")
    print(f"Python Version   : {py_ver}")
    print(f"Platform         : {os_plat}")
    print(f"Seeds            : train/dev={seed}, test_eval=2026, day_scale={seed}")
    print(f"Base Viol Rate   : {base_rate:.4f} (1.5% per rule)")
    print(
        f"Dataset Sizes    : train={train_calls}, dev={dev_calls}, "
        f"test_eval={test_eval_calls}, day_scale={num_calls:,} calls"
    )

    # 2. Train calibrated classifier strictly on TRAIN / tune thresholds strictly on DEV
    train_ds = generate_dataset(
        "train", train_calls, seed=seed, config=GeneratorConfig(default_violation_rate=0.05)
    )
    dev_ds = generate_dataset(
        "dev", dev_calls, seed=seed, config=GeneratorConfig(default_violation_rate=0.05)
    )
    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=seed))
    print(f"Classifier Train : {clf.train_seconds:.2f}s (TRAIN={train_calls}, DEV={dev_calls})", flush=True)

    # 3. Held-out TEST evaluation: annotator tag-level + violation-level P/R/F1 + Wilson CIs + ECE
    test_ds = generate_dataset(
        "test", test_eval_calls, seed=2026, config=GeneratorConfig(default_violation_rate=base_rate)
    )
    test_events = test_ds.all_events()
    test_tevs = test_ds.all_tagged_events()
    test_gt_pairs = test_ds.ground_truth_pairs()

    # Tag-level comparison (utterance x tag)
    probs_test = clf.predict_probabilities_batch(test_events)
    lex_test = [lexicon.annotate(ev) for ev in test_events]

    lex_tp = lex_pred = clf_tp = clf_pred = gt_tag_total = 0
    ece_y_true: list[int] = []
    ece_y_prob: list[float] = []
    for tev, lt, pmap in zip(test_tevs, lex_test, probs_test):
        for tag in ALL_INTENT_TAGS:
            is_pos = 1 if tev.has_tag(tag) else 0
            gt_tag_total += is_pos
            ece_y_true.append(is_pos)
            ece_y_prob.append(pmap[tag])

            in_lex = tag in lt.tags
            in_lc = in_lex or (pmap[tag] >= clf.thresholds[tag].accept_threshold)
            if in_lex:
                lex_pred += 1
                if is_pos:
                    lex_tp += 1
            if in_lc:
                clf_pred += 1
                if is_pos:
                    clf_tp += 1

    tag_lex_p, tag_lex_r, tag_lex_f1 = _precision_recall_f1_wilson(lex_tp, lex_pred, gt_tag_total)
    tag_lc_p, tag_lc_r, tag_lc_f1 = _precision_recall_f1_wilson(clf_tp, clf_pred, gt_tag_total)
    micro_ece = expected_calibration_error(
        np.array(ece_y_true, dtype=np.int32), np.array(ece_y_prob, dtype=np.float64)
    )

    # Violation-level comparison on held-out TEST
    v_lex_test, _ = audit_events(test_events, policy, lexicon, num_shards=1)
    pred_lex_viol = {(v.call_id, v.rule_id) for v in v_lex_test}
    tp_v_lex = len(pred_lex_viol & test_gt_pairs)
    vp_lex, vr_lex, vf1_lex = _precision_recall_f1_wilson(
        tp_v_lex, len(pred_lex_viol), len(test_gt_pairs)
    )

    pre_test = {(ev.call_id, ev.seq): p for ev, p in zip(test_events, probs_test)}

    class _PrecomputedLC:
        def annotate(self, ev: Event) -> TaggedEvent:
            lt = lexicon.annotate(ev)
            merged = dict(lt.tags)
            srcs = dict(lt.sources)
            for tag, prob in pre_test[(ev.call_id, ev.seq)].items():
                sp = clf.thresholds[tag]
                if prob >= sp.accept_threshold:
                    sc = calibrated_to_layer_b_confidence(prob, sp.accept_threshold)
                    if tag not in merged or sc > merged[tag]:
                        merged[tag] = max(merged.get(tag, 0.0), sc)
                        srcs[tag] = "lexicon+classifier" if tag in lt.tags else "classifier"
            return TaggedEvent(event=ev, tags=merged, sources=srcs)

    v_lc_test, _ = audit_events(test_events, policy, _PrecomputedLC(), num_shards=1)
    pred_lc_viol = {(v.call_id, v.rule_id) for v in v_lc_test}
    tp_v_lc = len(pred_lc_viol & test_gt_pairs)
    vp_lc, vr_lc, vf1_lc = _precision_recall_f1_wilson(
        tp_v_lc, len(pred_lc_viol), len(test_gt_pairs)
    )

    print("\n=== Held-Out TEST Evaluation (1,000 calls, 1.5% base rate) ===")
    print(
        f"Tag-level Lexicon-only    : P={tag_lex_p.point:.4f} [{tag_lex_p.low:.4f}, {tag_lex_p.high:.4f}], "
        f"R={tag_lex_r.point:.4f} [{tag_lex_r.low:.4f}, {tag_lex_r.high:.4f}], F1={tag_lex_f1:.4f}"
    )
    print(
        f"Tag-level Lex+Classifier  : P={tag_lc_p.point:.4f} [{tag_lc_p.low:.4f}, {tag_lc_p.high:.4f}], "
        f"R={tag_lc_r.point:.4f} [{tag_lc_r.low:.4f}, {tag_lc_r.high:.4f}], F1={tag_lc_f1:.4f}"
    )
    print(
        f"Violation Lexicon-only    : P={vp_lex.point:.4f} [{vp_lex.low:.4f}, {vp_lex.high:.4f}], "
        f"R={vr_lex.point:.4f} [{vr_lex.low:.4f}, {vr_lex.high:.4f}], F1={vf1_lex:.4f}"
    )
    print(
        f"Violation Lex+Classifier  : P={vp_lc.point:.4f} [{vp_lc.low:.4f}, {vp_lc.high:.4f}], "
        f"R={vr_lc.point:.4f} [{vr_lc.low:.4f}, {vr_lc.high:.4f}], F1={vf1_lc:.4f}"
    )
    print(f"Classifier Calibration ECE: {micro_ece:.5f} (10 bins across {len(ece_y_true):,} tag predictions)", flush=True)

    # 4. Day-scale 100,000-call run (single-process latency + routed E2E + delay + miss rate)
    # Use DEV/TEST mix for production day-scale simulation (1.5% violation rate).
    t_gen0 = time.perf_counter()
    half = num_calls // 2
    ds_part_a = generate_dataset(
        "dev", half, seed=seed, config=GeneratorConfig(default_violation_rate=base_rate)
    )
    ds_part_b = generate_dataset(
        "test", num_calls - half, seed=seed + 1, config=GeneratorConfig(default_violation_rate=base_rate)
    )
    day_calls = ds_part_a.calls + ds_part_b.calls
    day_events = [ev for c in day_calls for ev in c.events]
    t_gen1 = time.perf_counter()
    print(f"\n[bench] Generated {num_calls:,} calls ({len(day_events):,} events) in {t_gen1 - t_gen0:.2f}s", flush=True)

    # Single-process AuditEngine timing & per-event perf_counter_ns latency (uninstrumented by tracemalloc)
    t_sp0 = time.perf_counter()
    sp_engine = AuditEngine(policy, lexicon)
    latencies_ns: list[int] = []
    for ev in day_events:
        t_ev0 = time.perf_counter_ns()
        sp_engine.process_event(ev)
        latencies_ns.append(time.perf_counter_ns() - t_ev0)
    sp_engine.flush()
    t_sp1 = time.perf_counter()

    sp_elapsed = t_sp1 - t_sp0
    sp_ev_per_sec = len(day_events) / sp_elapsed
    lat_summary = compute_latency_summary(latencies_ns)
    del sp_engine, latencies_ns
    print(f"[bench] Single-process AuditEngine: {sp_ev_per_sec:,.0f} ev/s ({sp_elapsed:.2f}s)", flush=True)

    # Full end-to-end routed pipeline timing (Lexicon + Classifier + StubJudge + 1% audit sample)
    # Using OracleJudge ONLY as the audit_judge stand-in for human review to measure
    # estimator accuracy against the true injected miss rate on unflagged calls.
    gt_by_key = {
        (tev.event.call_id, tev.event.seq): tev
        for c in day_calls
        for tev in c.tagged_events
    }
    oracle_stand_in = OracleJudge(ground_truth_by_key=gt_by_key)

    t_e2e0 = time.perf_counter()
    routed = RoutedAuditPipeline(
        policy,
        lexicon,
        clf,
        judge=StubJudge(),
        audit_judge=oracle_stand_in,
        config=RouterConfig(seed=seed, audit_sample_rate=0.01),
    )
    routed_summary = routed.audit_stream(day_events)
    t_e2e1 = time.perf_counter()
    e2e_elapsed = (t_gen1 - t_gen0) + (t_e2e1 - t_e2e0)
    print(f"[bench] Routed pipeline E2E (100k): {e2e_elapsed:.2f}s", flush=True)

    # Measure tracemalloc peak Python allocations cleanly on a 10,000-call AuditEngine slice
    # alongside OS process peak RSS across the full 100k workload.
    tracemalloc.start()
    mem_engine = AuditEngine(policy, lexicon)
    mem_slice = day_events[: min(len(day_events), 105_000)]
    for ev in mem_slice:
        mem_engine.process_event(ev)
    mem_engine.flush()
    _cur_mem, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del mem_engine, mem_slice
    peak_traced_mb = peak_traced_bytes / (1024.0 * 1024.0)
    peak_rss_mb = _peak_rss_mb()

    # Detection delay in turns across matched violations
    gt_turn_map = {(lbl.call_id, lbl.rule_id): lbl.turn for call in day_calls for lbl in call.labels}
    delays: list[int] = []
    for v in routed_summary.violations:
        gt_turn = gt_turn_map.get((v.call_id, v.rule_id))
        if gt_turn is not None:
            delays.append(max(0, v.evidence_span.seq_end - gt_turn))
    delays_arr = np.array(delays, dtype=np.float64) if delays else np.array([0.0])

    # True unflagged miss rate vs 1% audit sample estimator (oracle stand-in, not human review)
    flagged_call_ids = {v.call_id for v in routed_summary.violations}
    true_viol_call_ids = {lbl.call_id for call in day_calls for lbl in call.labels}
    unflagged_calls = [c.call_id for c in day_calls if c.call_id not in flagged_call_ids]
    true_missed_unflagged = sum(1 for cid in unflagged_calls if cid in true_viol_call_ids)
    true_unflagged_miss_rate = (
        true_missed_unflagged / len(unflagged_calls) if unflagged_calls else 0.0
    )
    mr = routed_summary.miss_rate_estimate
    mr_ci = mr.unflagged_miss_rate

    # 5. Sharded scaling benchmark (1, 2, 4 spawned worker processes on identical 100k events)
    del gt_by_key, oracle_stand_in, ds_part_a, ds_part_b, day_calls, routed_summary
    shard_times: dict[int, float] = {}
    shard_eps: dict[int, float] = {}
    for n_workers in (1, 2, 4):
        t_sh, n_ev = _benchmark_sharding_workers(day_events, policy, lexicon, n_workers)
        shard_times[n_workers] = t_sh
        shard_eps[n_workers] = n_ev / t_sh
        print(f"[bench] {n_workers}-worker sharded: {shard_eps[n_workers]:,.0f} ev/s ({t_sh:.2f}s)", flush=True)

    print(f"\n=== Day-Scale Benchmark ({num_calls:,} calls, {len(day_events):,} events) ===")
    print(f"Dataset Gen Time         : {t_gen1 - t_gen0:.2f}s")
    print(f"Routed Audit E2E Time    : {e2e_elapsed:.2f}s (gen + Lex+Clf+StubJudge+1% sample)")
    print(f"Single-Process Throughput: {sp_ev_per_sec:,.0f} events/sec ({sp_elapsed:.2f}s)")
    print(f"1-Worker Spawned Process : {shard_eps[1]:,.0f} events/sec ({shard_times[1]:.2f}s)")
    print(f"2-Worker Sharded         : {shard_eps[2]:,.0f} events/sec ({shard_times[2]:.2f}s, {shard_eps[2] / sp_ev_per_sec:.2f}x vs single-proc)")
    print(f"4-Worker Sharded         : {shard_eps[4]:,.0f} events/sec ({shard_times[4]:.2f}s, {shard_eps[4] / sp_ev_per_sec:.2f}x vs single-proc)")
    print(
        f"Per-Event Latency (ns)   : p50={lat_summary.p50_us:.2f} us, "
        f"p95={lat_summary.p95_us:.2f} us, p99={lat_summary.p99_us:.2f} us"
    )
    print(f"Peak Memory              : tracemalloc(10k-call slice)={peak_traced_mb:.1f} MiB, OS Peak RSS(100k)={peak_rss_mb:.1f} MiB")
    print(
        f"Detection Delay (turns)  : mean={delays_arr.mean():.3f}, "
        f"p50={np.percentile(delays_arr, 50):.1f}, p95={np.percentile(delays_arr, 95):.1f}, max={delays_arr.max():.0f}"
    )
    print(
        f"Miss-Rate Estimate       : est={mr_ci.point:.4f} (95% Wilson [{mr_ci.low:.4f}, {mr_ci.high:.4f}]), "
        f"implied={mr.implied_missed_per_100k:.1f}/100k "
        f"[{mr.implied_missed_low_100k:.1f}, {mr.implied_missed_high_100k:.1f}] "
        f"(audited={mr.audited_unflagged_calls} via OracleJudge: oracle stand-in, not human review) "
        f"| true_unflagged_miss_rate={true_unflagged_miss_rate:.4f} "
        f"(true_missed={true_missed_unflagged}/{len(unflagged_calls)})"
    )

    return {
        "num_calls": num_calls,
        "num_events": len(day_events),
        "e2e_seconds": e2e_elapsed,
        "sp_ev_per_sec": sp_ev_per_sec,
        "shard_eps": shard_eps,
        "p50_us": lat_summary.p50_us,
        "p95_us": lat_summary.p95_us,
        "p99_us": lat_summary.p99_us,
        "peak_traced_mb": peak_traced_mb,
        "peak_rss_mb": peak_rss_mb,
        "ece": micro_ece,
    }
