"""Positive and negative unit tests for every Layer B Monitor rule type."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from voice_audit.models import Event
from voice_audit.monitors import compile_policy, compile_rule
from voice_audit.policy import Rule, load_policy, load_policy_yaml
from voice_audit.tags import tagged_event

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"


def _ev(
    seq: int,
    *,
    speaker: str = "agent",
    text: str = "hello",
    ts: float = 1733385600.0,
    call_id: str = "call-1",
    meta: dict[str, object] | None = None,
) -> Event:
    base_meta: dict[str, object] = {
        "agent_id": "agent-1",
        "agent_version": "1.0",
        "customer_timezone": "Asia/Kolkata",
        "consent": False,
        "verified": False,
    }
    if meta:
        base_meta.update(meta)
    return Event(
        call_id=call_id,
        seq=seq,
        ts=ts,
        speaker=speaker,
        text=text,
        meta=base_meta,
    )


def _run_monitor(rule: Rule, tagged_events: list[object]) -> list[object]:
    monitor = compile_rule(rule)
    state = monitor.initial_state()
    out: list[object] = []
    for item in tagged_events:
        state, violations = monitor.on_event(state, item)  # type: ignore[arg-type]
        out.extend(violations)
    out.extend(monitor.on_end(state))
    return out


def test_within_first_n_turns_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("ai_disclosure_within_2_turns")

    # Positive: customer speaks first, then agent discloses on agent turn 2.
    ok = _run_monitor(
        rule,
        [
            tagged_event(_ev(0, speaker="customer")),
            tagged_event(_ev(1, speaker="agent")),
            tagged_event(_ev(2, speaker="agent"), "ai_disclosure"),
        ],
    )
    assert ok == []

    # Negative 1: 2+ agent turns without disclosure emits once at deadline (turn 2).
    late = _run_monitor(
        rule,
        [
            tagged_event(_ev(0, speaker="agent")),
            tagged_event(_ev(1, speaker="agent")),
            tagged_event(_ev(2, speaker="agent"), "ai_disclosure"),
        ],
    )
    assert len(late) == 1
    assert late[0].evidence_span.seq_start == 0  # type: ignore[attr-defined]
    assert late[0].evidence_span.seq_end == 1  # type: ignore[attr-defined]

    # Negative 2: call ends after 1 agent turn without disclosure -> on_end triggers.
    short_call = _run_monitor(rule, [tagged_event(_ev(0, speaker="agent"))])
    assert len(short_call) == 1
    assert short_call[0].metadata["reason"] == "call_ended_before_deadline"  # type: ignore[attr-defined]


def test_within_first_n_turns_optional_fewer_turns() -> None:
    policy = load_policy_yaml(
        """
        version: "1.0"
        policy_id: "p"
        rules:
          - id: "r_opt"
            type: "within_first_n_turns"
            severity: "low"
            params:
              tag: "ai_disclosure"
              n: 2
              speaker: "agent"
              require_if_fewer_turns: false
        """
    )
    assert _run_monitor(policy.get_rule("r_opt"), [tagged_event(_ev(0, speaker="agent"))]) == []


def test_must_precede_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("recording_consent_before_data_collection")

    # Positive 1: consent_notice precedes data_collection.
    ok_tag = _run_monitor(
        rule,
        [
            tagged_event(_ev(0), "consent_notice"),
            tagged_event(_ev(1), "data_collection"),
        ],
    )
    assert ok_tag == []

    # Positive 2: meta['consent'] == True satisfies prerequisite.
    ok_meta = _run_monitor(
        rule,
        [tagged_event(_ev(0, meta={"consent": True}), "data_collection")],
    )
    assert ok_meta == []

    # Negative 1: data_collection before consent_notice.
    bad = _run_monitor(
        rule,
        [
            tagged_event(_ev(0), "data_collection"),
            tagged_event(_ev(1), "consent_notice"),
        ],
    )
    assert len(bad) == 1
    assert bad[0].evidence_span.seq_start == 0  # type: ignore[attr-defined]

    # Negative 2: same-turn with allow_same_turn=false violates.
    bad_same = _run_monitor(
        rule,
        [tagged_event(_ev(0), "consent_notice", "data_collection")],
    )
    assert len(bad_same) == 1


def test_never_after_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("no_solicitation_after_opt_out")  # grace_turns=1, speaker=agent

    # Positive: pitch before opt_out, 1 agent closing turn in grace window, customer turn ignored.
    ok = _run_monitor(
        rule,
        [
            tagged_event(_ev(0, speaker="agent"), "sales_pitch"),
            tagged_event(_ev(1, speaker="customer"), "opt_out"),
            tagged_event(_ev(2, speaker="agent"), "opt_out_honored"),
            tagged_event(_ev(3, speaker="customer")),
            tagged_event(_ev(4, speaker="agent")),  # clean follow-up without forbidden tags
        ],
    )
    assert ok == []

    # Negative: forbidden tag on agent turn 2 after opt_out (past grace_turns=1).
    bad = _run_monitor(
        rule,
        [
            tagged_event(_ev(0, speaker="customer"), "opt_out"),
            tagged_event(_ev(1, speaker="agent"), "opt_out_honored"),
            tagged_event(_ev(2, speaker="agent"), "sales_pitch"),
            tagged_event(_ev(3, speaker="agent"), "payment_request"),
        ],
    )
    assert len(bad) == 2
    assert [v.evidence_span.seq_start for v in bad] == [2, 3]  # type: ignore[attr-defined]


def test_respond_within_k_turns_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    opt_rule = policy.get_rule("opt_out_honored_within_1_turn")  # k=1
    esc_rule = policy.get_rule("human_escalation_within_2_turns")  # k=2

    # Positive k=1 and k=2
    assert (
        _run_monitor(
            opt_rule,
            [
                tagged_event(_ev(0, speaker="customer"), "opt_out"),
                tagged_event(_ev(1, speaker="agent"), "opt_out_honored"),
            ],
        )
        == []
    )
    assert (
        _run_monitor(
            esc_rule,
            [
                tagged_event(_ev(0, speaker="customer"), "escalation_request"),
                tagged_event(_ev(1, speaker="agent")),  # turn 1: still within budget
                tagged_event(_ev(2, speaker="agent"), "escalation_handoff"),  # turn 2: ok
            ],
        )
        == []
    )

    # Negative 1: k=1 missed on agent turn 1.
    bad_opt = _run_monitor(
        opt_rule,
        [
            tagged_event(_ev(0, speaker="customer"), "opt_out"),
            tagged_event(_ev(1, speaker="agent")),
            tagged_event(_ev(2, speaker="agent"), "opt_out_honored"),
        ],
    )
    assert len(bad_opt) == 1
    assert bad_opt[0].evidence_span.seq_start == 0  # type: ignore[attr-defined]
    assert bad_opt[0].evidence_span.seq_end == 1  # type: ignore[attr-defined]

    # Negative 2: k=2 still pending when call ends -> on_end emits violation!
    pending_end = _run_monitor(
        esc_rule,
        [
            tagged_event(_ev(0, speaker="customer"), "escalation_request"),
            tagged_event(_ev(1, speaker="agent")),
        ],
    )
    assert len(pending_end) == 1
    assert pending_end[0].metadata["reason"] == "pending_at_call_end"  # type: ignore[attr-defined]
    assert pending_end[0].evidence_span.seq_start == 0  # type: ignore[attr-defined]
    assert pending_end[0].evidence_span.seq_end == 1  # type: ignore[attr-defined]


def test_allowed_hours_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("allowed_calling_hours")  # 08:00-19:00 customer local time
    ist = ZoneInfo("Asia/Kolkata")
    ny = ZoneInfo("America/New_York")

    # Positive: 08:00:00 and 18:59:59 IST
    ts_open = datetime(2026, 12, 5, 8, 0, 0, tzinfo=ist).timestamp()
    ts_before_close = datetime(2026, 12, 5, 18, 59, 59, tzinfo=ist).timestamp()
    assert (
        _run_monitor(
            rule,
            [
                tagged_event(_ev(0, ts=ts_open, meta={"customer_timezone": "Asia/Kolkata"})),
                tagged_event(_ev(1, ts=ts_before_close, meta={"customer_timezone": "Asia/Kolkata"})),
            ],
        )
        == []
    )

    # Negative 1: 07:59:59 in NY (even though afternoon in UTC/IST!)
    ts_early_ny = datetime(2026, 12, 5, 7, 59, 59, tzinfo=ny).timestamp()
    bad_early = _run_monitor(
        rule,
        [tagged_event(_ev(0, ts=ts_early_ny, meta={"customer_timezone": "America/New_York"}))],
    )
    assert len(bad_early) == 1

    # Negative 2: exact 19:00:00 boundary is out of [08:00, 19:00); only 1 alert emitted per call.
    ts_close = datetime(2026, 12, 5, 19, 0, 0, tzinfo=ist).timestamp()
    bad_close = _run_monitor(
        rule,
        [
            tagged_event(_ev(0, ts=ts_close, meta={"customer_timezone": "Asia/Kolkata"})),
            tagged_event(_ev(1, ts=ts_close + 10, meta={"customer_timezone": "Asia/Kolkata"})),
        ],
    )
    assert len(bad_close) == 1

    # Negative 3: missing customer timezone fails closed when require_timezone=true.
    ev_no_tz = Event(
        call_id="c-notz",
        seq=0,
        ts=datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        speaker="agent",
        text="hi",
        meta={"agent_id": "a1"},
    )
    bad_tz = _run_monitor(rule, [tagged_event(ev_no_tz)])
    assert len(bad_tz) == 1
    assert bad_tz[0].metadata["reason"] == "missing_timezone"  # type: ignore[attr-defined]


def test_forbidden_pattern_luhn_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("no_card_number_leakage")

    # Positive: non-Luhn ref ID, and customer speaking card number (rule speaker=agent).
    assert (
        _run_monitor(
            rule,
            [
                tagged_event(_ev(0, speaker="agent", text="Your ref is 1234-5678-9012-3456.")),
                tagged_event(_ev(1, speaker="customer", text="My card is 4111-1111-1111-1111.")),
            ],
        )
        == []
    )

    # Negative: agent leaks two valid Luhn PANs in one turn -> 2 distinct spans & redacted text.
    bad = _run_monitor(
        rule,
        [
            tagged_event(
                _ev(
                    0,
                    speaker="agent",
                    text="Try 4111-1111-1111-1111 or 5555555555554444.",
                )
            )
        ],
    )
    assert len(bad) == 2
    assert bad[0].violation_id != bad[1].violation_id  # type: ignore[attr-defined]
    assert "4111-1111-1111-1111" not in bad[0].evidence_text  # type: ignore[attr-defined]
    assert "1111" in bad[0].evidence_text  # type: ignore[attr-defined]


def test_semantic_monitor_positive_and_negative() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("no_threats_or_coercion")  # min_confidence=0.70, speaker=agent

    # Positive: below threshold or spoken by customer.
    assert (
        _run_monitor(
            rule,
            [
                tagged_event(_ev(0, speaker="agent"), confidences={"threat": 0.69}),
                tagged_event(_ev(1, speaker="customer"), confidences={"threat": 0.99}),
            ],
        )
        == []
    )

    # Negative: agent meets/exceeds threshold.
    bad = _run_monitor(
        rule,
        [tagged_event(_ev(0, speaker="agent", text="Police will come"), confidences={"threat": 0.85})],
    )
    assert len(bad) == 1
    assert bad[0].confidence == pytest.approx(0.85)  # type: ignore[attr-defined]


def test_monitor_purity_and_disabled_rule_compilation() -> None:
    policy = load_policy_yaml(
        """
        version: "1.0"
        policy_id: "p"
        rules:
          - id: "r_disabled"
            type: "semantic"
            severity: "high"
            enabled: false
            params:
              tag: "threat"
              description: "disabled"
          - id: "r_enabled"
            type: "within_first_n_turns"
            severity: "high"
            params:
              tag: "ai_disclosure"
              n: 1
        """
    )
    monitors = compile_policy(policy)
    assert len(monitors) == 1
    m = monitors[0]
    st0 = m.initial_state()
    st1, v1 = m.on_event(st0, tagged_event(_ev(0, speaker="agent")))
    st2, v2 = m.on_event(st0, tagged_event(_ev(0, speaker="agent")))
    assert st1 == st2
    assert v1 == v2
    assert len(v1) == 1
