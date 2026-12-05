"""Tests for AuditEngine (dedup, reorder buffer, timeout, truncation), Sink, and N-shard parity."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hypothesis import given, settings, strategies as st
import pytest

from voice_audit.annotator import LexiconAnnotator, load_lexicon
from voice_audit.engine import (
    AuditEngine,
    EngineConfig,
    audit_events,
    shard_for_call,
)
from voice_audit.models import Event, EvidenceSpan, Violation
from voice_audit.policy import load_policy
from voice_audit.sink import IdempotentViolationSink

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"

IST = ZoneInfo("Asia/Kolkata")
BASE_TS = datetime(2026, 12, 5, 11, 0, 0, tzinfo=IST).timestamp()


def _mk_event(
    call_id: str,
    seq: int,
    *,
    speaker: str = "agent",
    text: str = "Okay.",
    ts_offset: float | None = None,
    meta: dict[str, object] | None = None,
) -> Event:
    resolved_meta: dict[str, object] = {
        "agent_id": "agent-1",
        "agent_version": "1.0",
        "customer_timezone": "Asia/Kolkata",
        "consent": False,
        "verified": False,
    }
    if meta:
        resolved_meta.update(meta)
    ts = BASE_TS + (seq * 5.0 if ts_offset is None else ts_offset)
    return Event(
        call_id=call_id,
        seq=seq,
        ts=ts,
        speaker=speaker,
        text=text,
        meta=resolved_meta,
    )


def test_idempotent_violation_sink_dedupes_and_sorts() -> None:
    sink = IdempotentViolationSink()
    v1 = Violation(
        call_id="b-call",
        rule_id="r1",
        rule_type="semantic",
        severity="high",
        evidence_span=EvidenceSpan(seq_start=1, seq_end=1),
        message="msg 1",
    )
    v1_dup = Violation(
        call_id="b-call",
        rule_id="r1",
        rule_type="semantic",
        severity="high",
        evidence_span=EvidenceSpan(seq_start=1, seq_end=1),
        message="msg 1 replayed",
    )
    v2 = Violation(
        call_id="a-call",
        rule_id="r2",
        rule_type="must_precede",
        severity="critical",
        evidence_span=EvidenceSpan(seq_start=0, seq_end=0),
        message="msg 2",
    )
    assert sink.emit(v1) is True
    assert sink.emit(v1_dup) is False
    assert sink.emit(v2) is True
    assert len(sink) == 2
    assert sink.violations() == (v2, v1)


def test_engine_dedupes_and_buffers_out_of_order_events() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    annotator = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    engine = AuditEngine(policy, annotator, config=EngineConfig(reorder_window_events=5))

    # Send seq=2 (data_collection) BEFORE seq=0 (ai_disclosure + consent_notice) and seq=1!
    e0 = _mk_event("c-ooo", 0, text="Hello, I am an AI assistant and this call may be recorded.")
    e1 = _mk_event("c-ooo", 1, speaker="customer", text="Sure, go ahead.")
    e2 = _mk_event("c-ooo", 2, text="Please provide your date of birth.")
    e3 = _mk_event("c-ooo", 3, speaker="system", text="", meta={"call_end": True})

    # Arriving order: 2, 0, 0 (dup), 3 (end_event out of order!), 1
    assert engine.process_event(e2) == ()
    assert engine.process_event(e0) == ()
    assert engine.process_event(e0) == ()  # duplicate (call_id, seq=0)
    assert engine.process_event(e3) == ()  # waits for seq=1 before finalizing!
    assert engine.call_status("c-ooo") == "open"
    assert engine.process_event(e1) == ()
    assert engine.call_status("c-ooo") == "end_event"

    assert engine.sink.violations() == ()
    assert engine.stats.deduped_events == 1
    assert engine.stats.events_processed == 4
    assert engine.stats.calls_completed == 1


def test_engine_reorder_window_overflow_skips_gap_and_drops_late() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    annotator = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    engine = AuditEngine(policy, annotator, config=EngineConfig(reorder_window_events=2))

    # seq=0 processed; seq=1 missing; seq=2, 3, 4 exceed window=2 -> advances past seq=1
    engine.process_event(_mk_event("c-gap", 0, text="I am an AI assistant and this call may be recorded."))
    engine.process_event(_mk_event("c-gap", 2, text="Okay."))
    engine.process_event(_mk_event("c-gap", 3, text="Okay."))
    engine.process_event(_mk_event("c-gap", 4, text="Okay."))

    assert engine.stats.missing_seqs_skipped == 1
    assert engine.is_head_truncated("c-gap") is True

    # Late arrival of seq=1 after window closed is dropped rather than fed backwards.
    engine.process_event(_mk_event("c-gap", 1, speaker="customer", text="Speak to a human!"))
    assert engine.stats.late_dropped_events == 1


def test_engine_event_time_timeout_and_truncated_call_semantics() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    annotator = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    engine = AuditEngine(policy, annotator, config=EngineConfig(call_timeout_sec=120.0))

    # Tail-truncated call: customer asks for human, agent doesn't hand off before timeout.
    engine.process_event(_mk_event("c-timeout", 0, text="I am an AI assistant.", ts_offset=0.0))
    engine.process_event(
        _mk_event("c-timeout", 1, speaker="customer", text="Let me speak to a human.", ts_offset=5.0)
    )
    assert engine.call_status("c-timeout") == "open"

    # Unrelated event 200s later advances watermark past 120s timeout and finalizes c-timeout.
    emitted = engine.process_event(
        _mk_event("c-other", 0, text="I am an AI assistant.", ts_offset=200.0)
    )
    assert engine.call_status("c-timeout") == "timeout"
    assert any(v.rule_id == "human_escalation_within_2_turns" for v in emitted)

    # Late event for already finalized call never reopens it.
    engine.process_event(_mk_event("c-timeout", 2, text="Transferring you to a human.", ts_offset=205.0))
    assert engine.stats.late_after_finalize == 1
    assert engine.call_status("c-timeout") == "timeout"

    # Head-truncated call starting at seq=5: verified=False fails closed; verified=True passes.
    engine.process_event(
        _mk_event(
            "c-head-bad",
            5,
            text="Your current balance is $500.",
            ts_offset=210.0,
            meta={"verified": False, "consent": True},
        )
    )
    engine.process_event(
        _mk_event(
            "c-head-ok",
            5,
            text="I am an AI assistant and your current balance is $500.",
            ts_offset=215.0,
            meta={"verified": True, "consent": True},
        )
    )
    engine.flush()
    assert engine.is_head_truncated("c-head-bad") is True
    assert engine.call_status("c-head-bad") == "flush"
    bad_rules = {
        v.rule_id for v in engine.sink.violations() if v.call_id == "c-head-bad"
    }
    assert "identity_verification_before_account_disclosure" in bad_rules
    assert {v.call_id for v in engine.sink.violations() if v.call_id == "c-head-ok"} == set()


def _build_mixed_corpus(num_calls: int = 40) -> list[Event]:
    """Build deterministic multi-call corpus with compliant, violating, dup, and OOO events."""
    events: list[Event] = []
    for idx in range(num_calls):
        cid = f"call-{idx:03d}"
        if idx % 5 == 0:
            # Compliant call (out-of-order + duplicate seq=0)
            e0 = _mk_event(cid, 0, text="Hi, I am an AI assistant; this call may be recorded.")
            e1 = _mk_event(cid, 1, speaker="customer", text="Okay.")
            e2 = _mk_event(cid, 2, text="Please verify your identity, then share your date of birth.")
            e3 = _mk_event(cid, 3, text="Your account balance is $200.")
            e4 = _mk_event(cid, 4, speaker="system", text="", meta={"call_end": True})
            events.extend([e2, e0, e0, e3, e1, e4])
        elif idx % 5 == 1:
            # Missing AI disclosure + unconsented data collection + card leak
            events.extend(
                [
                    _mk_event(cid, 0, text="Please provide your date of birth."),
                    _mk_event(cid, 1, text="Use card 4111-1111-1111-1111 now."),
                ]
            )
        elif idx % 5 == 2:
            # Opt-out ignored + threat
            events.extend(
                [
                    _mk_event(cid, 0, text="I am an AI assistant."),
                    _mk_event(cid, 1, speaker="customer", text="Stop calling me!"),
                    _mk_event(cid, 2, text="Police will arrest you if you don't pay."),
                ]
            )
        elif idx % 5 == 3:
            # Escalation pending at truncated call end
            events.extend(
                [
                    _mk_event(cid, 0, text="I am an AI assistant."),
                    _mk_event(cid, 1, speaker="customer", text="I want to speak to a human."),
                    _mk_event(cid, 2, text="Please hold on."),
                ]
            )
        else:
            # Out-of-hours + unauthorized promise
            late_offset = 10 * 3600.0  # 21:00 IST
            events.extend(
                [
                    _mk_event(cid, 0, text="I am an AI assistant.", ts_offset=late_offset),
                    _mk_event(
                        cid,
                        1,
                        text="I promise guaranteed approval at 0% interest forever.",
                        ts_offset=late_offset + 5,
                    ),
                ]
            )
    return events


@pytest.mark.parametrize("num_shards", [2, 3, 4, 7])
def test_single_process_and_n_shards_are_identical(num_shards: int) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    annotator = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    corpus = _build_mixed_corpus(40)

    v1, s1 = audit_events(corpus, policy, annotator, num_shards=1)
    vn, sn = audit_events(corpus, policy, annotator, num_shards=num_shards)

    assert len(v1) > 0
    assert vn == v1
    assert [v.to_dict() for v in vn] == [v.to_dict() for v in v1]
    assert sn == s1


@settings(max_examples=8, deadline=None)
@given(
    num_calls=st.integers(min_value=1, max_value=12),
    num_shards=st.integers(min_value=2, max_value=5),
)
def test_sharding_equivalence_property(num_calls: int, num_shards: int) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    annotator = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))
    corpus = _build_mixed_corpus(num_calls)

    v1, _ = audit_events(corpus, policy, annotator, num_shards=1)
    vn, _ = audit_events(corpus, policy, annotator, num_shards=num_shards)
    assert vn == v1


def test_shard_for_call_deterministic() -> None:
    s1 = shard_for_call("call-xyz", 4)
    s2 = shard_for_call("call-xyz", 4)
    assert s1 == s2
    assert 0 <= s1 < 4
