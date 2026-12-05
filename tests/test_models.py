"""Unit and property-based tests for Event, EvidenceSpan, and Violation contracts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math

from hypothesis import given, strategies as st
import pytest

from voice_audit.models import (
    VALID_SPEAKERS,
    Event,
    EvidenceSpan,
    Violation,
    compute_violation_id,
)


def _valid_event_dict() -> dict[str, object]:
    return {
        "call_id": "call-001",
        "seq": 0,
        "ts": 1733380000.0,
        "speaker": "agent",
        "text": "Hello, I am an AI assistant calling from Yubi.",
        "meta": {
            "agent_id": "agent-alpha",
            "agent_version": "1.2.0",
            "customer_timezone": "Asia/Kolkata",
            "consent": False,
            "verified": False,
        },
    }


def test_event_valid_construction_and_roundtrip() -> None:
    raw = _valid_event_dict()
    ev = Event.from_dict(raw)
    assert ev.call_id == "call-001"
    assert ev.seq == 0
    assert ev.ts == 1733380000.0
    assert ev.speaker == "agent"
    assert ev.customer_timezone() == "Asia/Kolkata"
    assert ev.local_datetime().tzinfo is not None
    assert Event.from_dict(ev.to_dict()) == ev
    json.dumps(ev.to_dict())


def test_event_accepts_iso_and_aware_datetime_timestamps() -> None:
    base = _valid_event_dict()
    dt = datetime(2026, 12, 5, 10, 30, 0, tzinfo=timezone.utc)
    ev_dt = Event(**{**base, "ts": dt})
    ev_iso_z = Event(**{**base, "ts": "2026-12-05T10:30:00Z"})
    ev_iso_offset = Event(**{**base, "ts": "2026-12-05T16:00:00+05:30"})
    assert ev_dt.ts == ev_iso_z.ts == ev_iso_offset.ts == dt.timestamp()


def test_event_meta_is_immutable() -> None:
    ev = Event.from_dict(_valid_event_dict())
    with pytest.raises(TypeError):
        ev.meta["consent"] = True  # type: ignore[index]


@pytest.mark.parametrize("missing_key", ["call_id", "seq", "ts", "speaker", "text", "meta"])
def test_event_from_dict_rejects_missing_field(missing_key: str) -> None:
    raw = _valid_event_dict()
    del raw[missing_key]
    with pytest.raises(ValueError, match="Missing required Event fields"):
        Event.from_dict(raw)


def test_event_from_dict_rejects_unknown_field_in_strict_mode() -> None:
    raw = _valid_event_dict()
    raw["extra_key"] = 123
    with pytest.raises(ValueError, match="Unknown Event fields"):
        Event.from_dict(raw)


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"call_id": 123}, TypeError),
        ({"call_id": "   "}, ValueError),
        ({"seq": "0"}, TypeError),
        ({"seq": True}, TypeError),
        ({"seq": -1}, ValueError),
        ({"ts": True}, TypeError),
        ({"ts": None}, TypeError),
        ({"ts": float("nan")}, ValueError),
        ({"ts": float("inf")}, ValueError),
        ({"ts": -5.0}, ValueError),
        ({"ts": "not-a-timestamp"}, ValueError),
        ({"ts": "2026-12-05T10:00:00"}, ValueError),
        ({"ts": datetime(2026, 12, 5, 10, 0, 0)}, ValueError),
        ({"speaker": 99}, TypeError),
        ({"speaker": "unknown_bot"}, ValueError),
        ({"text": None}, TypeError),
        ({"text": 42}, TypeError),
        ({"meta": None}, TypeError),
        ({"meta": ["bad"]}, TypeError),
        ({"meta": {1: "bad_key"}}, TypeError),
        ({"meta": {"consent": "yes"}}, TypeError),
        ({"meta": {"verified": 1}}, TypeError),
        ({"meta": {"agent_id": ""}}, ValueError),
        ({"meta": {"agent_version": 12}}, TypeError),
        ({"meta": {"customer_timezone": "Mars/Olympus"}}, ValueError),
        (
            {"meta": {"customer_timezone": "UTC", "timezone": "Asia/Kolkata"}},
            ValueError,
        ),
        ({"meta": {"score": float("nan")}}, ValueError),
    ],
)
def test_event_rejects_mistyped_or_invalid_fields(
    overrides: dict[str, object], exc_type: type[Exception]
) -> None:
    raw = _valid_event_dict()
    raw.update(overrides)
    with pytest.raises(exc_type):
        Event.from_dict(raw)


def test_evidence_span_validation() -> None:
    span = EvidenceSpan(seq_start=1, seq_end=3, char_start=5, char_end=21)
    assert EvidenceSpan.from_dict(span.to_dict()) == span

    with pytest.raises(TypeError):
        EvidenceSpan(seq_start=True, seq_end=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EvidenceSpan(seq_start=3, seq_end=1)
    with pytest.raises(ValueError):
        EvidenceSpan(seq_start=0, seq_end=0, char_start=0, char_end=None)
    with pytest.raises(ValueError):
        EvidenceSpan(seq_start=0, seq_end=0, char_start=10, char_end=5)


def test_violation_deterministic_id_and_strict_validation() -> None:
    span = EvidenceSpan(seq_start=2, seq_end=4)
    v1 = Violation(
        call_id="call-42",
        rule_id="recording_consent_before_data_collection",
        rule_type="must_precede",
        severity="critical",
        evidence_span=span,
        message="Data collected before consent notice.",
        evidence_text="What is your PAN?",
        confidence=1.0,
    )
    v2 = Violation(
        call_id="call-42",
        rule_id="recording_consent_before_data_collection",
        rule_type="must_precede",
        severity="critical",
        evidence_span=span,
        message="Different wording for same span.",
        evidence_text="Different excerpt.",
        confidence=0.95,
    )
    assert len(v1.violation_id or "") == 64
    assert v1.violation_id == v2.violation_id == compute_violation_id(
        "call-42", "recording_consent_before_data_collection", span
    )
    assert Violation.from_dict(v1.to_dict()) == v1

    different_span = EvidenceSpan(seq_start=2, seq_end=5)
    assert v1.violation_id != compute_violation_id(
        "call-42", "recording_consent_before_data_collection", different_span
    )


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"call_id": ""}, ValueError),
        ({"rule_id": 123}, TypeError),
        ({"rule_type": "invented_rule_type"}, ValueError),
        ({"severity": "urgent"}, ValueError),
        ({"evidence_span": {"seq_start": 0, "seq_end": 0}}, TypeError),
        ({"message": "   "}, ValueError),
        ({"evidence_text": None}, TypeError),
        ({"confidence": True}, TypeError),
        ({"confidence": -0.1}, ValueError),
        ({"confidence": 1.1}, ValueError),
        ({"confidence": math.nan}, ValueError),
        ({"violation_id": ""}, ValueError),
        ({"violation_id": 999}, TypeError),
    ],
)
def test_violation_rejects_invalid_fields(
    overrides: dict[str, object], exc_type: type[Exception]
) -> None:
    kwargs: dict[str, object] = {
        "call_id": "c1",
        "rule_id": "r1",
        "rule_type": "must_precede",
        "severity": "high",
        "evidence_span": EvidenceSpan(seq_start=0, seq_end=1),
        "message": "Violation detected",
    }
    kwargs.update(overrides)
    with pytest.raises(exc_type):
        Violation(**kwargs)  # type: ignore[arg-type]


def test_violation_from_dict_rejects_missing_and_null_id() -> None:
    span = EvidenceSpan(seq_start=0, seq_end=0)
    payload = Violation(
        call_id="c1",
        rule_id="r1",
        rule_type="semantic",
        severity="high",
        evidence_span=span,
        message="Threat detected",
    ).to_dict()

    with pytest.raises(ValueError, match="Missing required Violation fields"):
        incomplete = dict(payload)
        del incomplete["message"]
        Violation.from_dict(incomplete)

    with pytest.raises(TypeError, match="violation_id"):
        null_id = dict(payload)
        null_id["violation_id"] = None
        Violation.from_dict(null_id)


@given(
    call_id=st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != ""),
    seq=st.integers(min_value=0, max_value=10_000),
    ts=st.floats(min_value=0.0, max_value=2_000_000_000.0, allow_nan=False, allow_infinity=False),
    speaker=st.sampled_from(sorted(VALID_SPEAKERS)),
    text=st.text(max_size=120),
    consent=st.booleans(),
    verified=st.booleans(),
)
def test_event_roundtrip_property(
    call_id: str,
    seq: int,
    ts: float,
    speaker: str,
    text: str,
    consent: bool,
    verified: bool,
) -> None:
    ev = Event(
        call_id=call_id,
        seq=seq,
        ts=ts,
        speaker=speaker,
        text=text,
        meta={"consent": consent, "verified": verified},
    )
    assert Event.from_dict(ev.to_dict()) == ev


@given(
    call_id=st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != ""),
    rule_id=st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != ""),
    seq_start=st.integers(min_value=0, max_value=500),
    delta=st.integers(min_value=0, max_value=50),
)
def test_violation_id_determinism_property(
    call_id: str, rule_id: str, seq_start: int, delta: int
) -> None:
    span = EvidenceSpan(seq_start=seq_start, seq_end=seq_start + delta)
    id_a = compute_violation_id(call_id, rule_id, span)
    id_b = compute_violation_id(call_id, rule_id, span)
    assert id_a == id_b
    assert len(id_a) == 64
