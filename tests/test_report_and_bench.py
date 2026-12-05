"""Tests for self-contained HTML report, XSS safety, ECE, and CLI run/bench commands."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from voice_audit.bench import (
    expected_calibration_error,
    run_benchmark,
    run_sample_profile,
)
from voice_audit.cli import main
from voice_audit.drift import DailyRatePoint, DriftAlarm
from voice_audit.estimator import estimate_miss_rate
from voice_audit.models import Event, EvidenceSpan, Violation
from voice_audit.policy import load_policy
from voice_audit.report import build_report_data, compute_latency_summary, render_report_html

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"


def test_expected_calibration_error_bounds() -> None:
    y_true = np.array([1, 0, 1, 0], dtype=np.int32)
    perfect = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    assert expected_calibration_error(y_true, perfect) == pytest.approx(0.0)

    bad = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    assert expected_calibration_error(y_true, bad) == pytest.approx(1.0)


def test_report_html_is_self_contained_and_escapes_xss() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    ts = datetime(2026, 12, 5, 11, 0, tzinfo=ZoneInfo("Asia/Kolkata")).timestamp()
    evil_text = '<script>alert("xss")</script> Police will arrest you.'
    ev = Event(
        call_id="c-xss",
        seq=0,
        ts=ts,
        speaker="agent",
        text=evil_text,
        meta={"agent_version": "2.1.0", "customer_timezone": "Asia/Kolkata"},
    )
    viol = Violation(
        call_id="c-xss",
        rule_id="no_threats_or_coercion",
        rule_type="semantic",
        severity="critical",
        evidence_span=EvidenceSpan(seq_start=0, seq_end=0),
        message="Threat detected",
        evidence_text=evil_text,
    )
    miss = estimate_miss_rate(
        audited_total=10, audited_violations=0, total_calls=100, unflagged_calls=99
    )
    day = ev.timestamp_utc.date()
    data = build_report_data(
        title="Test Report",
        policy=policy,
        events=[ev],
        violations=[viol],
        escalated_calls=1,
        human_review_calls=0,
        elapsed_seconds=0.5,
        miss_rate=miss,
        daily_points=[DailyRatePoint("2.1.0", day, 100, 5, 0.05)],
        drift_alarms=[DriftAlarm("2.1.0", day, 0.05, 0.02, 0.06, 100, 5)],
        latencies_ns=[15_000, 40_000, 120_000],
    )
    html_doc = render_report_html(data)

    # Self-contained: no external HTTP/CDN links or external scripts
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "<svg" in html_doc
    assert "CUSUM Drift Alarms" in html_doc
    assert "c-xss" in html_doc
    # Untrusted transcript script tags are escaped
    assert '<script>alert("xss")</script>' not in html_doc
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc


def test_latency_summary_percentiles() -> None:
    lat = compute_latency_summary([10_000, 20_000, 30_000, 40_000, 50_000])
    assert lat.count == 5
    assert lat.p50_us == pytest.approx(30.0)
    assert lat.p99_us >= lat.p95_us >= lat.p50_us


def test_cli_run_and_bench_smoke(tmp_path: Path) -> None:
    out_html = tmp_path / "report.html"
    rc_run = main(["run", "--calls", "60", "--out", str(out_html)])
    assert rc_run == 0
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "Voice Agent Compliance Audit Report" in content

    # Smoke test run_sample_profile and run_benchmark on small call counts
    res = run_benchmark(num_calls=40, seed=42)
    assert res["num_calls"] == 40
    assert res["sp_ev_per_sec"] > 0.0
    assert res["p99_us"] >= res["p50_us"]

    rc_bench = main(["bench", "--calls", "40"])
    assert rc_bench == 0
