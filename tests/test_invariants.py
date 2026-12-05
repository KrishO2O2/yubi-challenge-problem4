"""Invariant property tests (Hypothesis) and time-based reorder_window_sec tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import random
from zoneinfo import ZoneInfo

from hypothesis import given, settings, strategies as st
import pytest

from voice_audit.annotator import LexiconAnnotator, load_lexicon
from voice_audit.engine import AuditEngine, EngineConfig, audit_events
from voice_audit.models import Event, Violation
from voice_audit.monitors import compile_policy
from voice_audit.policy import Policy, load_policy, load_policy_yaml
from voice_audit.simulate import (
    DEFAULT_RULE_IDS,
    GeneratorConfig,
    generate_call,
    generate_dataset,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"

IST = ZoneInfo("Asia/Kolkata")
BASE_TS = datetime(2026, 12, 5, 11, 0, 0, tzinfo=IST).timestamp()


def _policy_and_annotator() -> tuple[Policy, LexiconAnnotator]:
    return (
        load_policy(DEFAULT_POLICY_PATH),
        LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH)),
    )


def _mk_ev(
    call_id: str,
    seq: int,
    *,
    ts_offset: float,
    speaker: str = "agent",
    text: str = "Okay.",
) -> Event:
    return Event(
        call_id=call_id,
        seq=seq,
        ts=BASE_TS + ts_offset,
        speaker=speaker,
        text=text,
        meta={
            "agent_id": "a1",
            "agent_version": "1.0",
            "customer_timezone": "Asia/Kolkata",
            "consent": False,
            "verified": False,
        },
    )


def test_reorder_window_sec_overflow_and_boundary() -> None:
    policy, annotator = _policy_and_annotator()

    # Boundary: max_ts_seen - min_buffered_ts == 10.0 <= reorder_window_sec=10.0 stays buffered.
    eng_within = AuditEngine(
        policy,
        annotator,
        config=EngineConfig(reorder_window_events=100, reorder_window_sec=10.0),
    )
    eng_within.process_event(
        _mk_ev("c-sec", 0, ts_offset=0.0, text="I am an AI assistant and this call may be recorded.")
    )
    eng_within.process_event(_mk_ev("c-sec", 2, ts_offset=5.0, text="Please provide your date of birth."))
    eng_within.process_event(_mk_ev("c-sec", 3, ts_offset=15.0, text="Okay."))
    assert eng_within.stats.missing_seqs_skipped == 0
    assert eng_within.stats.events_processed == 1
    eng_within.process_event(_mk_ev("c-sec", 1, ts_offset=2.0, speaker="customer", text="Okay."))
    assert eng_within.stats.events_processed == 4

    # Overflow: max_ts_seen - min_buffered_ts == 11.0 > 10.0 forces flush past missing seq=1.
    eng_over = AuditEngine(
        policy,
        annotator,
        config=EngineConfig(reorder_window_events=100, reorder_window_sec=10.0),
    )
    eng_over.process_event(
        _mk_ev("c-sec-over", 0, ts_offset=0.0, text="I am an AI assistant and this call may be recorded.")
    )
    eng_over.process_event(_mk_ev("c-sec-over", 2, ts_offset=5.0, text="Okay."))
    eng_over.process_event(_mk_ev("c-sec-over", 3, ts_offset=16.0, text="Okay."))
    assert eng_over.stats.missing_seqs_skipped == 1
    assert eng_over.stats.events_processed == 3
    assert eng_over.is_head_truncated("c-sec-over") is True

    # Late arrival of skipped seq=1 is dropped.
    eng_over.process_event(_mk_ev("c-sec-over", 1, ts_offset=3.0, speaker="customer", text="Speak to a human."))
    assert eng_over.stats.late_dropped_events == 1


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    batch_size=st.integers(min_value=1, max_value=7),
    num_shards=st.integers(min_value=1, max_value=5),
)
def test_property_determinism_batching_and_sharding(
    seed: int, batch_size: int, num_shards: int
) -> None:
    policy, annotator = _policy_and_annotator()
    ds = generate_dataset(
        "train",
        10,
        seed=seed,
        config=GeneratorConfig(default_violation_rate=0.15),
    )
    events = ds.all_events()

    # One-shot single-process
    v_single, _ = audit_events(events, policy, annotator, num_shards=1)

    # Chunked batch ingestion via AuditEngine
    eng_batched = AuditEngine(policy, annotator)
    for start in range(0, len(events), batch_size):
        for ev in events[start : start + batch_size]:
            eng_batched.process_event(ev)
    eng_batched.flush()
    assert eng_batched.sink.violations() == v_single

    # Sharded execution
    v_sharded, _ = audit_events(events, policy, annotator, num_shards=num_shards)
    assert v_sharded == v_single


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    dup_mask=st.lists(st.booleans(), min_size=1, max_size=40),
    shuffle_seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_idempotency_under_random_duplication(
    seed: int, dup_mask: list[bool], shuffle_seed: int
) -> None:
    policy, annotator = _policy_and_annotator()
    ds = generate_dataset(
        "dev",
        6,
        seed=seed,
        config=GeneratorConfig(default_violation_rate=0.20),
    )
    original = ds.all_events()
    v_clean, _ = audit_events(original, policy, annotator)

    # Duplicate arbitrary events (some immediately, some appended later).
    with_dups = list(original)
    rng = random.Random(shuffle_seed)
    extra_dups: list[Event] = []
    for idx, ev in enumerate(original):
        if dup_mask[idx % len(dup_mask)]:
            extra_dups.append(ev)
            if rng.random() < 0.5:
                with_dups.append(ev)
    rng.shuffle(extra_dups)
    with_dups.extend(extra_dups)

    v_duped, stats_duped = audit_events(with_dups, policy, annotator)
    assert v_duped == v_clean
    assert stats_duped.deduped_events >= 0
    assert len({v.violation_id for v in v_duped}) == len(v_duped)


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    perm_seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_reorder_tolerance_within_window(seed: int, perm_seed: int) -> None:
    policy, annotator = _policy_and_annotator()
    call = generate_call(
        f"c-re-{seed}",
        "train",
        random.Random(seed),
        GeneratorConfig(default_violation_rate=0.25),
    )
    events = list(call.events)
    cfg = EngineConfig(reorder_window_events=len(events) + 2)

    v_ordered, _ = audit_events(events, policy, annotator, config=cfg)

    shuffled = list(events)
    random.Random(perm_seed).shuffle(shuffled)
    v_reordered, _ = audit_events(shuffled, policy, annotator, config=cfg)
    assert v_reordered == v_ordered


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    cut_idx=st.integers(min_value=1, max_value=20),
)
def test_property_monotonicity_appending_events_never_removes_inline_violations(
    seed: int, cut_idx: int
) -> None:
    policy, annotator = _policy_and_annotator()
    call = generate_call(
        f"c-mono-{seed}",
        "train",
        random.Random(seed),
        GeneratorConfig(default_violation_rate=0.25),
    )
    events = call.events
    split_at = min(cut_idx, len(events))

    # Streaming inline safety violations emitted BEFORE on_end() on prefix vs full stream.
    eng_prefix = AuditEngine(policy, annotator)
    for ev in events[:split_at]:
        eng_prefix.process_event(ev)
    prefix_ids = {v.violation_id for v in eng_prefix.sink.violations()}

    eng_full = AuditEngine(policy, annotator)
    for ev in events:
        eng_full.process_event(ev)
    eng_full.flush()
    full_ids = {v.violation_id for v in eng_full.sink.violations()}

    assert prefix_ids.issubset(full_ids)


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_property_rule_isolation(seed: int) -> None:
    base_policy, annotator = _policy_and_annotator()
    extra_rule_yaml = """
    version: "1.0"
    policy_id: "extended"
    rules:
    """
    _ = extra_rule_yaml
    extra_policy = load_policy_yaml(
        """
        version: "1.0"
        policy_id: "extra"
        rules:
          - id: "extra_forbidden_word"
            type: "forbidden_pattern"
            severity: "low"
            params:
              pattern: "\\\\bloan\\\\b"
              case_sensitive: false
        """
    )
    combined_policy = Policy(
        version=base_policy.version,
        policy_id="combined",
        rules=base_policy.rules + extra_policy.rules,
    )

    ds = generate_dataset("train", 8, seed=seed, config=GeneratorConfig(default_violation_rate=0.20))
    events = ds.all_events()

    v_base, _ = audit_events(events, base_policy, annotator)
    v_combined, _ = audit_events(events, combined_policy, annotator)

    filtered = tuple(v for v in v_combined if v.rule_id != "extra_forbidden_word")
    assert filtered == v_base


@settings(max_examples=15, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    head_cut=st.integers(min_value=0, max_value=4),
    tail_drop=st.integers(min_value=1, max_value=4),
)
def test_property_truncated_calls_resolve_per_semantics(
    seed: int, head_cut: int, tail_drop: int
) -> None:
    policy, annotator = _policy_and_annotator()
    call = generate_call(
        f"c-trunc-{seed}",
        "train",
        random.Random(seed),
        GeneratorConfig(default_violation_rate=0.20),
    )
    events = call.events
    end_idx = max(head_cut, len(events) - tail_drop)
    sliced = events[head_cut:end_idx]

    eng = AuditEngine(policy, annotator)
    for ev in sliced:
        eng.process_event(ev)
    eng.flush()

    if not sliced:
        assert eng.stats.calls_total == 0
        assert eng.sink.violations() == ()
        return

    assert eng.stats.calls_total == 1
    assert eng.call_status(call.call_id) == "flush"
    assert eng.stats.calls_truncated == 1
    if head_cut > 0:
        assert eng.is_head_truncated(call.call_id) is True
        assert eng.stats.head_truncated_calls == 1
    else:
        assert eng.is_head_truncated(call.call_id) is False
    # Verify deterministic replay produces identical verdicts.
    eng2 = AuditEngine(policy, annotator)
    for ev in sliced:
        eng2.process_event(ev)
    eng2.flush()
    assert eng2.sink.violations() == eng.sink.violations()
