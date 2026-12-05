"""Stateful per-call audit engine with dedup, reorder buffering, finalization, and sharding.

Invariant:
1. Per-call deduplication by (call_id, seq) ensures duplicate deliveries never alter monitor state.
2. Out-of-order events within the configured reorder window are buffered and delivered to
   Layer B monitors in strictly ascending seq order; late events behind the window are dropped.
3. Truncated call semantics:
   - Head-truncated calls (first observed seq > 0 or unrecoverable sequence gaps) drain buffered
     events in ascending seq order once the reorder window closes or at call finalization, and
     monitors fail closed unless prerequisites are satisfied by observed events or meta flags.
   - Tail-truncated calls (stream EOF or event-time timeout without an explicit call_end event)
     drain any buffered events in order and execute Monitor.on_end(state) for every rule.
   - Completed or timed-out calls never reopen on subsequent late events.
4. Sharding by deterministic call_id hash % N across worker processes produces identical
   deduplicated violations and canonical ordering as single-process execution.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any, TextIO

from voice_audit.annotator import Annotator, NullAnnotator
from voice_audit.models import Event, Violation
from voice_audit.monitors import Monitor, compile_policy
from voice_audit.policy import (
    AllowedHoursParams,
    ForbiddenPatternParams,
    MustPrecedeParams,
    NeverAfterParams,
    Policy,
    RespondWithinKTurnsParams,
    SemanticParams,
    WithinFirstNTurnsParams,
    parse_policy,
)
from voice_audit.sink import IdempotentViolationSink


class StreamInputError(ValueError):
    """Raised when an input JSONL event stream contains invalid JSON or schema errors."""


def is_end_event(event: Event) -> bool:
    """Return True if event explicitly signals call termination."""
    if event.meta.get("call_end") is True:
        return True
    if event.speaker == "system" and event.meta.get("event_type") == "call_end":
        return True
    return False


def shard_for_call(call_id: str, num_shards: int) -> int:
    """Deterministically assign call_id to a shard index in [0, num_shards)."""
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError("call_id must be a non-empty str")
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards < 1:
        raise ValueError(f"num_shards must be an int >= 1, got {num_shards!r}")
    digest = hashlib.blake2b(call_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Configuration controlling reorder buffering and event-time timeouts."""

    reorder_window_events: int = 16
    reorder_window_sec: float | None = None
    call_timeout_sec: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.reorder_window_events, bool) or not isinstance(
            self.reorder_window_events, int
        ):
            raise TypeError("reorder_window_events must be an int")
        if self.reorder_window_events < 0:
            raise ValueError("reorder_window_events must be >= 0")

        if self.reorder_window_sec is not None:
            if isinstance(self.reorder_window_sec, bool) or not isinstance(
                self.reorder_window_sec, (int, float)
            ):
                raise TypeError("reorder_window_sec must be float/int or None")
            f_re = float(self.reorder_window_sec)
            if not math.isfinite(f_re) or f_re < 0.0:
                raise ValueError("reorder_window_sec must be finite and >= 0")
            object.__setattr__(self, "reorder_window_sec", f_re)

        if self.call_timeout_sec is not None:
            if isinstance(self.call_timeout_sec, bool) or not isinstance(
                self.call_timeout_sec, (int, float)
            ):
                raise TypeError("call_timeout_sec must be float/int or None")
            f_to = float(self.call_timeout_sec)
            if not math.isfinite(f_to) or f_to <= 0.0:
                raise ValueError("call_timeout_sec must be finite and > 0")
            object.__setattr__(self, "call_timeout_sec", f_to)


@dataclass(slots=True)
class EngineStats:
    """Deterministic processing counters across ingested and audited calls."""

    events_received: int = 0
    events_processed: int = 0
    deduped_events: int = 0
    late_dropped_events: int = 0
    late_after_finalize: int = 0
    missing_seqs_skipped: int = 0
    calls_total: int = 0
    calls_completed: int = 0
    calls_timed_out: int = 0
    calls_truncated: int = 0
    head_truncated_calls: int = 0
    violations_emitted: int = 0

    def merge(self, other: EngineStats) -> None:
        """Accumulate counters from a worker shard."""
        self.events_received += other.events_received
        self.events_processed += other.events_processed
        self.deduped_events += other.deduped_events
        self.late_dropped_events += other.late_dropped_events
        self.late_after_finalize += other.late_after_finalize
        self.missing_seqs_skipped += other.missing_seqs_skipped
        self.calls_total += other.calls_total
        self.calls_completed += other.calls_completed
        self.calls_timed_out += other.calls_timed_out
        self.calls_truncated += other.calls_truncated
        self.head_truncated_calls += other.head_truncated_calls
        self.violations_emitted += other.violations_emitted


@dataclass(slots=True)
class _CallState:
    call_id: str
    monitor_states: list[Any]
    next_seq: int = 0
    seen_seqs: set[int] = field(default_factory=set)
    buffer: dict[int, Event] = field(default_factory=dict)
    max_ts_seen: float = 0.0
    last_event_ts: float = 0.0
    first_processed_seq: int | None = None
    head_truncated: bool = False
    finalized: bool = False
    finalize_reason: str | None = None


class AuditEngine:
    """Stateful per-call auditing engine orchestrating Layer A annotators and Layer B monitors."""

    def __init__(
        self,
        policy: Policy,
        annotator: Annotator | None = None,
        *,
        config: EngineConfig | None = None,
        sink: IdempotentViolationSink | None = None,
    ) -> None:
        self.policy = policy
        self.monitors: tuple[Monitor, ...] = compile_policy(policy)
        self.annotator: Annotator = annotator if annotator is not None else NullAnnotator()
        self.config = config if config is not None else EngineConfig()
        self.sink = sink if sink is not None else IdempotentViolationSink()
        self.stats = EngineStats()
        self._calls: dict[str, _CallState] = {}
        self._watermark_ts: float = 0.0

    def _get_or_create_call(self, event: Event) -> _CallState:
        call_state = self._calls.get(event.call_id)
        if call_state is None:
            call_state = _CallState(
                call_id=event.call_id,
                monitor_states=[m.initial_state() for m in self.monitors],
                max_ts_seen=event.ts,
                last_event_ts=event.ts,
            )
            self._calls[event.call_id] = call_state
            self.stats.calls_total += 1
        return call_state

    def _emit(self, violations: Iterable[Violation], out: list[Violation]) -> None:
        for v in violations:
            if self.sink.emit(v):
                self.stats.violations_emitted += 1
                out.append(v)

    def _apply_event_to_monitors(
        self, call_state: _CallState, event: Event, out: list[Violation]
    ) -> bool:
        if call_state.first_processed_seq is None:
            call_state.first_processed_seq = event.seq
            if event.seq > 0 and not call_state.head_truncated:
                call_state.head_truncated = True
                self.stats.head_truncated_calls += 1

        tagged = self.annotator.annotate(event)
        for idx, monitor in enumerate(self.monitors):
            next_st, emitted = monitor.on_event(call_state.monitor_states[idx], tagged)
            call_state.monitor_states[idx] = next_st
            self._emit(emitted, out)
        self.stats.events_processed += 1
        return is_end_event(event)

    def _drain_contiguous(self, call_state: _CallState, out: list[Violation]) -> bool:
        saw_end = False
        while call_state.next_seq in call_state.buffer:
            ev = call_state.buffer.pop(call_state.next_seq)
            call_state.next_seq += 1
            if self._apply_event_to_monitors(call_state, ev, out):
                saw_end = True
                break
        return saw_end

    def _drain_window_overflow(
        self, call_state: _CallState, out: list[Violation]
    ) -> bool:
        saw_end = False
        while call_state.buffer and not saw_end:
            min_seq = min(call_state.buffer)
            max_seq = max(call_state.buffer)
            min_ts = call_state.buffer[min_seq].ts

            count_exceeded = len(call_state.buffer) > self.config.reorder_window_events
            span_exceeded = (max_seq - call_state.next_seq) > self.config.reorder_window_events
            time_exceeded = (
                self.config.reorder_window_sec is not None
                and (call_state.max_ts_seen - min_ts) > self.config.reorder_window_sec
            )
            if not (count_exceeded or span_exceeded or time_exceeded):
                break

            skipped = min_seq - call_state.next_seq
            if skipped > 0:
                self.stats.missing_seqs_skipped += skipped
                if not call_state.head_truncated:
                    call_state.head_truncated = True
                    self.stats.head_truncated_calls += 1
            call_state.next_seq = min_seq
            if self._drain_contiguous(call_state, out):
                saw_end = True
                break
        return saw_end

    def _finalize_call(
        self, call_state: _CallState, *, reason: str, out: list[Violation]
    ) -> None:
        if call_state.finalized:
            return

        if reason != "end_event":
            # Drain all remaining buffered events in ascending seq order before on_end().
            while call_state.buffer:
                min_seq = min(call_state.buffer)
                skipped = min_seq - call_state.next_seq
                if skipped > 0:
                    self.stats.missing_seqs_skipped += skipped
                    if not call_state.head_truncated:
                        call_state.head_truncated = True
                        self.stats.head_truncated_calls += 1
                call_state.next_seq = min_seq
                ev = call_state.buffer.pop(min_seq)
                call_state.next_seq += 1
                ended_by_event = self._apply_event_to_monitors(call_state, ev, out)
                if ended_by_event:
                    reason = "end_event"
                    break
        if call_state.buffer:
            self.stats.late_after_finalize += len(call_state.buffer)

        for idx, monitor in enumerate(self.monitors):
            end_violations = monitor.on_end(call_state.monitor_states[idx])
            self._emit(end_violations, out)

        call_state.buffer.clear()
        call_state.finalized = True
        call_state.finalize_reason = reason
        if reason == "end_event":
            self.stats.calls_completed += 1
        elif reason == "timeout":
            self.stats.calls_timed_out += 1
        else:
            self.stats.calls_truncated += 1

    def expire_timed_out(self, watermark_ts: float) -> tuple[Violation, ...]:
        """Finalize any open calls whose last_event_ts is older than call_timeout_sec."""
        if self.config.call_timeout_sec is None:
            return ()
        out: list[Violation] = []
        cutoff = watermark_ts - self.config.call_timeout_sec
        for call_id in sorted(self._calls):
            st = self._calls[call_id]
            if not st.finalized and st.last_event_ts <= cutoff:
                self._finalize_call(st, reason="timeout", out=out)
        return tuple(out)

    def process_event(self, event: Event) -> tuple[Violation, ...]:
        """Ingest one event, deduplicate/buffer out-of-order seqs, and emit new violations."""
        if not isinstance(event, Event):
            raise TypeError(f"event must be an Event, got {type(event).__name__}")

        self.stats.events_received += 1
        if event.ts > self._watermark_ts:
            self._watermark_ts = event.ts

        out: list[Violation] = []
        if self.config.call_timeout_sec is not None:
            out.extend(self.expire_timed_out(self._watermark_ts))

        call_state = self._get_or_create_call(event)
        if call_state.finalized:
            if event.seq in call_state.seen_seqs:
                self.stats.deduped_events += 1
            else:
                self.stats.late_after_finalize += 1
            return tuple(out)

        if event.seq in call_state.seen_seqs:
            self.stats.deduped_events += 1
            return tuple(out)

        if event.seq < call_state.next_seq:
            call_state.seen_seqs.add(event.seq)
            self.stats.late_dropped_events += 1
            return tuple(out)

        call_state.seen_seqs.add(event.seq)
        if event.ts > call_state.max_ts_seen:
            call_state.max_ts_seen = event.ts
        call_state.last_event_ts = event.ts
        call_state.buffer[event.seq] = event

        saw_end = self._drain_contiguous(call_state, out)
        if not saw_end:
            saw_end = self._drain_window_overflow(call_state, out)
        if saw_end:
            self._finalize_call(call_state, reason="end_event", out=out)

        return tuple(out)

    def flush(self) -> tuple[Violation, ...]:
        """Drain all buffered events and finalize all remaining open calls (tail-truncated)."""
        out: list[Violation] = []
        for call_id in sorted(self._calls):
            st = self._calls[call_id]
            if not st.finalized:
                self._finalize_call(st, reason="flush", out=out)
        return tuple(out)

    def call_status(self, call_id: str) -> str | None:
        """Return finalization status ('end_event', 'timeout', 'flush', or 'open')."""
        st = self._calls.get(call_id)
        if st is None:
            return None
        return st.finalize_reason if st.finalized else "open"

    def is_head_truncated(self, call_id: str) -> bool:
        """Return True if call_id experienced missing prefix or gap-skipped sequences."""
        st = self._calls.get(call_id)
        return bool(st is not None and st.head_truncated)


def _rule_params_to_dict(params: Any) -> dict[str, Any]:
    if isinstance(params, WithinFirstNTurnsParams):
        return {
            "tag": params.tag,
            "n": params.n,
            "speaker": params.speaker,
            "require_if_fewer_turns": params.require_if_fewer_turns,
        }
    if isinstance(params, MustPrecedeParams):
        data: dict[str, Any] = {
            "prerequisite_tag": params.prerequisite_tag,
            "target_tag": params.target_tag,
            "allow_same_turn": params.allow_same_turn,
            "require_prerequisite_always": params.require_prerequisite_always,
        }
        if params.meta_satisfied_flag is not None:
            data["meta_satisfied_flag"] = params.meta_satisfied_flag
        return data
    if isinstance(params, NeverAfterParams):
        return {
            "trigger_tag": params.trigger_tag,
            "forbidden_tags": list(params.forbidden_tags),
            "grace_turns": params.grace_turns,
            "speaker": params.speaker,
        }
    if isinstance(params, RespondWithinKTurnsParams):
        return {
            "trigger_tag": params.trigger_tag,
            "response_tag": params.response_tag,
            "k": params.k,
            "trigger_speaker": params.trigger_speaker,
            "response_speaker": params.response_speaker,
            "fail_if_call_ends": params.fail_if_call_ends,
        }
    if isinstance(params, AllowedHoursParams):
        data = {
            "start_time": params.start_time,
            "end_time": params.end_time,
            "timezone_meta_key": params.timezone_meta_key,
            "require_timezone": params.require_timezone,
        }
        if params.fallback_timezone is not None:
            data["fallback_timezone"] = params.fallback_timezone
        return data
    if isinstance(params, ForbiddenPatternParams):
        return {
            "pattern": params.pattern,
            "validators": list(params.validators),
            "speaker": params.speaker,
            "case_sensitive": params.case_sensitive,
            "redact_in_evidence": params.redact_in_evidence,
        }
    if isinstance(params, SemanticParams):
        data = {
            "tag": params.tag,
            "description": params.description,
            "speaker": params.speaker,
            "min_confidence": params.min_confidence,
            "examples": list(params.examples),
        }
        if params.judge_band is not None:
            data["judge_band"] = list(params.judge_band)
        return data
    raise TypeError(f"Unsupported RuleParams type: {type(params).__name__}")


def _policy_to_dict(policy: Policy) -> dict[str, Any]:
    return {
        "version": policy.version,
        "policy_id": policy.policy_id,
        "description": policy.description,
        "rules": [
            {
                "id": rule.id,
                "type": rule.type,
                "severity": rule.severity,
                "description": rule.description,
                "enabled": rule.enabled,
                "params": _rule_params_to_dict(rule.params),
            }
            for rule in policy.rules
        ],
    }


def _worker_audit_shard(
    event_dicts: Sequence[dict[str, Any]],
    policy_dict: dict[str, Any],
    annotator: Annotator,
    config: EngineConfig,
) -> tuple[list[dict[str, Any]], EngineStats]:
    policy = parse_policy(policy_dict)
    engine = AuditEngine(policy=policy, annotator=annotator, config=config)
    for raw in event_dicts:
        engine.process_event(Event.from_dict(raw))
    engine.flush()
    return [v.to_dict() for v in engine.sink.violations()], engine.stats


def audit_events(
    events: Iterable[Event],
    policy: Policy,
    annotator: Annotator | None = None,
    *,
    config: EngineConfig | None = None,
    num_shards: int = 1,
) -> tuple[tuple[Violation, ...], EngineStats]:
    """Audit an event stream in 1 or N worker processes sharded by hash(call_id) % N."""
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards < 1:
        raise ValueError(f"num_shards must be an int >= 1, got {num_shards!r}")

    resolved_config = config if config is not None else EngineConfig()
    resolved_annotator: Annotator = annotator if annotator is not None else NullAnnotator()

    if num_shards == 1:
        engine = AuditEngine(
            policy=policy, annotator=resolved_annotator, config=resolved_config
        )
        for ev in events:
            engine.process_event(ev)
        engine.flush()
        return engine.sink.violations(), engine.stats

    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for ev in events:
        if not isinstance(ev, Event):
            raise TypeError(f"events must yield Event instances, got {type(ev).__name__}")
        shard_idx = shard_for_call(ev.call_id, num_shards)
        buckets[shard_idx].append(ev.to_dict())

    non_empty = [b for b in buckets if b]
    if not non_empty:
        return (), EngineStats()

    policy_dict = _policy_to_dict(policy)
    sink = IdempotentViolationSink()
    total_stats = EngineStats()

    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(num_shards, len(non_empty)), mp_context=mp_ctx
    ) as pool:
        futures = [
            pool.submit(
                _worker_audit_shard,
                bucket,
                policy_dict,
                resolved_annotator,
                resolved_config,
            )
            for bucket in non_empty
        ]
        for fut in futures:
            violation_dicts, shard_stats = fut.result()
            sink.emit_many(Violation.from_dict(vd) for vd in violation_dicts)
            total_stats.merge(shard_stats)

    return sink.violations(), total_stats


def _iter_jsonl_handle(handle: TextIO) -> Iterable[Event]:
    for line_no, raw_line in enumerate(handle, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise StreamInputError(f"Malformed JSON at line {line_no}: {exc}") from exc
        try:
            yield Event.from_dict(parsed)
        except (TypeError, ValueError) as exc:
            raise StreamInputError(f"Invalid Event at line {line_no}: {exc}") from exc


def iter_events_jsonl(source: Path | TextIO) -> Iterable[Event]:
    """Stream and strictly validate Event records from a JSONL file path or open text stream."""
    if isinstance(source, Path):
        if not source.is_file():
            raise StreamInputError(f"Events file does not exist: {source}")
        with source.open("r", encoding="utf-8") as handle:
            yield from _iter_jsonl_handle(handle)
        return
    yield from _iter_jsonl_handle(source)


def load_events_jsonl(source: Path | TextIO) -> list[Event]:
    """Load and strictly validate all Event records from a JSONL file path or stream."""
    return list(iter_events_jsonl(source))
