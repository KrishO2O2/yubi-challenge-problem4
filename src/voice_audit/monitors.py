"""Pure, deterministic Layer B policy monitors over tagged voice-call events.

Invariant: Every Monitor is strictly pure (no I/O, no globals, no wall-clock access)
with immutable per-call state transitions `on_event(state, event) -> (new_state, violations)`
and end-of-call evaluation `on_end(state) -> violations`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from voice_audit.models import Event, EvidenceSpan, Violation
from voice_audit.policy import (
    AllowedHoursParams,
    ForbiddenPatternParams,
    MustPrecedeParams,
    NeverAfterParams,
    Policy,
    PolicyError,
    RespondWithinKTurnsParams,
    Rule,
    SemanticParams,
    WithinFirstNTurnsParams,
)
from voice_audit.tags import TaggedEvent, coerce_tagged_event
from voice_audit.validators import ValidatorFn, get_validator


def _speaker_matches(expected: str, actual: str) -> bool:
    return expected == "any" or actual == expected


def _redact_span(text: str, start: int, end: int) -> str:
    segment = text[start:end]
    digit_indices = [idx for idx, ch in enumerate(segment) if ch.isdigit()]
    if len(digit_indices) <= 4:
        masked = "".join("*" if ch.isdigit() else ch for ch in segment)
    else:
        keep_from = set(digit_indices[-4:])
        masked = "".join(
            "*" if (ch.isdigit() and idx not in keep_from) else ch
            for idx, ch in enumerate(segment)
        )
    return f"{text[:start]}{masked}{text[end:]}"


class Monitor(Protocol):
    """Pure state-machine interface for a compiled policy rule monitor."""

    rule: Rule

    def initial_state(self) -> Any:
        """Return initial immutable per-call state."""

    def on_event(
        self, state: Any, event: TaggedEvent | Event
    ) -> tuple[Any, tuple[Violation, ...]]:
        """Process one ordered event and return (next_state, emitted_violations)."""

    def on_end(self, state: Any) -> tuple[Violation, ...]:
        """Finalize call evaluation and return any pending end-of-call violations."""


@dataclass(frozen=True, slots=True)
class _WithinFirstNTurnsState:
    call_id: str | None = None
    seen_turns: int = 0
    satisfied: bool = False
    violated: bool = False
    first_seq: int | None = None
    last_seq: int | None = None


@dataclass(frozen=True, slots=True)
class WithinFirstNTurnsMonitor:
    """Enforces that a required tag appears within the first N matching turns."""

    rule: Rule
    params: WithinFirstNTurnsParams

    def initial_state(self) -> _WithinFirstNTurnsState:
        return _WithinFirstNTurnsState()

    def on_event(
        self, state: _WithinFirstNTurnsState | None, event: TaggedEvent | Event
    ) -> tuple[_WithinFirstNTurnsState, tuple[Violation, ...]]:
        st = self.initial_state() if state is None else state
        tagged = coerce_tagged_event(event)
        ev = tagged.event
        if not _speaker_matches(self.params.speaker, ev.speaker):
            return st, ()

        seen = st.seen_turns + 1
        first_seq = ev.seq if st.first_seq is None else st.first_seq
        last_seq = ev.seq

        if st.satisfied or st.violated:
            return (
                _WithinFirstNTurnsState(
                    call_id=ev.call_id,
                    seen_turns=seen,
                    satisfied=st.satisfied,
                    violated=st.violated,
                    first_seq=first_seq,
                    last_seq=last_seq,
                ),
                (),
            )

        if tagged.has_tag(self.params.tag) and seen <= self.params.n:
            return (
                _WithinFirstNTurnsState(
                    call_id=ev.call_id,
                    seen_turns=seen,
                    satisfied=True,
                    violated=False,
                    first_seq=first_seq,
                    last_seq=last_seq,
                ),
                (),
            )

        if seen >= self.params.n:
            span = EvidenceSpan(seq_start=first_seq, seq_end=ev.seq)
            violation = Violation(
                call_id=ev.call_id,
                rule_id=self.rule.id,
                rule_type=self.rule.type,
                severity=self.rule.severity,
                evidence_span=span,
                message=(
                    f"Required tag {self.params.tag!r} did not occur within first "
                    f"{self.params.n} {self.params.speaker} turn(s)"
                ),
                evidence_text=ev.text,
                metadata={"seen_turns": seen, "deadline_turns": self.params.n},
            )
            return (
                _WithinFirstNTurnsState(
                    call_id=ev.call_id,
                    seen_turns=seen,
                    satisfied=False,
                    violated=True,
                    first_seq=first_seq,
                    last_seq=last_seq,
                ),
                (violation,),
            )

        return (
            _WithinFirstNTurnsState(
                call_id=ev.call_id,
                seen_turns=seen,
                satisfied=False,
                violated=False,
                first_seq=first_seq,
                last_seq=last_seq,
            ),
            (),
        )

    def on_end(
        self, state: _WithinFirstNTurnsState | None
    ) -> tuple[Violation, ...]:
        if state is None or state.satisfied or state.violated:
            return ()
        if not self.params.require_if_fewer_turns:
            return ()
        if (
            state.call_id is None
            or state.seen_turns == 0
            or state.first_seq is None
            or state.last_seq is None
        ):
            return ()
        span = EvidenceSpan(seq_start=state.first_seq, seq_end=state.last_seq)
        return (
            Violation(
                call_id=state.call_id,
                rule_id=self.rule.id,
                rule_type=self.rule.type,
                severity=self.rule.severity,
                evidence_span=span,
                message=(
                    f"Call ended after {state.seen_turns} {self.params.speaker} turn(s) "
                    f"without required tag {self.params.tag!r}"
                ),
                metadata={
                    "seen_turns": state.seen_turns,
                    "deadline_turns": self.params.n,
                    "reason": "call_ended_before_deadline",
                },
            ),
        )


@dataclass(frozen=True, slots=True)
class _MustPrecedeState:
    call_id: str | None = None
    prereq_seen: bool = False
    meta_satisfied: bool = False
    first_seq: int | None = None
    last_seq: int | None = None


@dataclass(frozen=True, slots=True)
class MustPrecedeMonitor:
    """Enforces that prerequisite_tag (or meta flag) precedes target_tag."""

    rule: Rule
    params: MustPrecedeParams

    def initial_state(self) -> _MustPrecedeState:
        return _MustPrecedeState()

    def on_event(
        self, state: _MustPrecedeState | None, event: TaggedEvent | Event
    ) -> tuple[_MustPrecedeState, tuple[Violation, ...]]:
        st = self.initial_state() if state is None else state
        tagged = coerce_tagged_event(event)
        ev = tagged.event

        first_seq = ev.seq if st.first_seq is None else st.first_seq
        meta_flag = self.params.meta_satisfied_flag
        meta_ok = st.meta_satisfied or (
            meta_flag is not None and ev.meta.get(meta_flag) is True
        )
        has_prereq = tagged.has_tag(self.params.prerequisite_tag)
        has_target = tagged.has_tag(self.params.target_tag)

        if self.params.allow_same_turn:
            prereq_satisfied = st.prereq_seen or has_prereq or meta_ok
            next_prereq_seen = st.prereq_seen or has_prereq
        else:
            prereq_satisfied = st.prereq_seen or meta_ok
            next_prereq_seen = st.prereq_seen or has_prereq

        violations: tuple[Violation, ...] = ()
        if has_target and not prereq_satisfied:
            violations = (
                Violation(
                    call_id=ev.call_id,
                    rule_id=self.rule.id,
                    rule_type=self.rule.type,
                    severity=self.rule.severity,
                    evidence_span=EvidenceSpan(seq_start=ev.seq, seq_end=ev.seq),
                    message=(
                        f"Tag {self.params.target_tag!r} occurred before required "
                        f"prerequisite {self.params.prerequisite_tag!r}"
                    ),
                    evidence_text=ev.text,
                    metadata={
                        "prerequisite_tag": self.params.prerequisite_tag,
                        "target_tag": self.params.target_tag,
                    },
                ),
            )

        return (
            _MustPrecedeState(
                call_id=ev.call_id,
                prereq_seen=next_prereq_seen,
                meta_satisfied=meta_ok,
                first_seq=first_seq,
                last_seq=ev.seq,
            ),
            violations,
        )

    def on_end(self, state: _MustPrecedeState | None) -> tuple[Violation, ...]:
        if state is None or not self.params.require_prerequisite_always:
            return ()
        if state.prereq_seen or state.meta_satisfied:
            return ()
        if state.call_id is None or state.first_seq is None or state.last_seq is None:
            return ()
        return (
            Violation(
                call_id=state.call_id,
                rule_id=self.rule.id,
                rule_type=self.rule.type,
                severity=self.rule.severity,
                evidence_span=EvidenceSpan(
                    seq_start=state.first_seq, seq_end=state.last_seq
                ),
                message=(
                    f"Required prerequisite {self.params.prerequisite_tag!r} "
                    "never occurred before call end"
                ),
                metadata={"reason": "prerequisite_missing_at_call_end"},
            ),
        )


@dataclass(frozen=True, slots=True)
class _NeverAfterState:
    triggered: bool = False
    trigger_seq: int | None = None
    turns_after_trigger: int = 0


@dataclass(frozen=True, slots=True)
class NeverAfterMonitor:
    """Enforces that forbidden_tags never appear after trigger_tag (+ grace_turns)."""

    rule: Rule
    params: NeverAfterParams

    def initial_state(self) -> _NeverAfterState:
        return _NeverAfterState()

    def on_event(
        self, state: _NeverAfterState | None, event: TaggedEvent | Event
    ) -> tuple[_NeverAfterState, tuple[Violation, ...]]:
        st = self.initial_state() if state is None else state
        tagged = coerce_tagged_event(event)
        ev = tagged.event

        if not st.triggered:
            if tagged.has_tag(self.params.trigger_tag):
                return (
                    _NeverAfterState(
                        triggered=True, trigger_seq=ev.seq, turns_after_trigger=0
                    ),
                    (),
                )
            return st, ()

        if not _speaker_matches(self.params.speaker, ev.speaker):
            return st, ()

        turns = st.turns_after_trigger + 1
        next_state = _NeverAfterState(
            triggered=True, trigger_seq=st.trigger_seq, turns_after_trigger=turns
        )
        if turns <= self.params.grace_turns:
            return next_state, ()

        matched = [ft for ft in self.params.forbidden_tags if tagged.has_tag(ft)]
        if not matched:
            return next_state, ()

        violation = Violation(
            call_id=ev.call_id,
            rule_id=self.rule.id,
            rule_type=self.rule.type,
            severity=self.rule.severity,
            evidence_span=EvidenceSpan(seq_start=ev.seq, seq_end=ev.seq),
            message=(
                f"Forbidden tag(s) {matched} appeared after {self.params.trigger_tag!r} "
                f"(grace_turns={self.params.grace_turns})"
            ),
            evidence_text=ev.text,
            metadata={
                "trigger_seq": st.trigger_seq,
                "forbidden_tags": matched,
                "turns_after_trigger": turns,
            },
        )
        return next_state, (violation,)

    def on_end(self, state: _NeverAfterState | None) -> tuple[Violation, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class _PendingObligation:
    trigger_seq: int
    turns_elapsed: int = 0


@dataclass(frozen=True, slots=True)
class _RespondWithinKTurnsState:
    call_id: str | None = None
    pending: tuple[_PendingObligation, ...] = ()
    last_seq: int | None = None


@dataclass(frozen=True, slots=True)
class RespondWithinKTurnsMonitor:
    """Enforces that every trigger_tag receives response_tag within K response turns."""

    rule: Rule
    params: RespondWithinKTurnsParams

    def initial_state(self) -> _RespondWithinKTurnsState:
        return _RespondWithinKTurnsState()

    def on_event(
        self, state: _RespondWithinKTurnsState | None, event: TaggedEvent | Event
    ) -> tuple[_RespondWithinKTurnsState, tuple[Violation, ...]]:
        st = self.initial_state() if state is None else state
        tagged = coerce_tagged_event(event)
        ev = tagged.event

        remaining: list[_PendingObligation] = []
        violations: list[Violation] = []

        if st.pending and _speaker_matches(self.params.response_speaker, ev.speaker):
            if tagged.has_tag(self.params.response_tag):
                for ob in st.pending:
                    if ob.turns_elapsed + 1 > self.params.k:
                        violations.append(
                            Violation(
                                call_id=ev.call_id,
                                rule_id=self.rule.id,
                                rule_type=self.rule.type,
                                severity=self.rule.severity,
                                evidence_span=EvidenceSpan(
                                    seq_start=ob.trigger_seq, seq_end=ev.seq
                                ),
                                message=(
                                    f"Response {self.params.response_tag!r} exceeded "
                                    f"k={self.params.k} turn deadline for {self.params.trigger_tag!r}"
                                ),
                                evidence_text=ev.text,
                                metadata={
                                    "trigger_tag": self.params.trigger_tag,
                                    "response_tag": self.params.response_tag,
                                    "deadline_turns": self.params.k,
                                },
                            )
                        )
            else:
                for ob in st.pending:
                    elapsed = ob.turns_elapsed + 1
                    if elapsed >= self.params.k:
                        violations.append(
                            Violation(
                                call_id=ev.call_id,
                                rule_id=self.rule.id,
                                rule_type=self.rule.type,
                                severity=self.rule.severity,
                                evidence_span=EvidenceSpan(
                                    seq_start=ob.trigger_seq, seq_end=ev.seq
                                ),
                                message=(
                                    f"Missing required {self.params.response_tag!r} within "
                                    f"k={self.params.k} turn(s) of {self.params.trigger_tag!r}"
                                ),
                                evidence_text=ev.text,
                                metadata={
                                    "trigger_tag": self.params.trigger_tag,
                                    "response_tag": self.params.response_tag,
                                    "deadline_turns": self.params.k,
                                },
                            )
                        )
                    else:
                        remaining.append(
                            _PendingObligation(
                                trigger_seq=ob.trigger_seq, turns_elapsed=elapsed
                            )
                        )
        else:
            remaining.extend(st.pending)

        same_turn_satisfied = _speaker_matches(
            self.params.response_speaker, ev.speaker
        ) and tagged.has_tag(self.params.response_tag)
        if (
            _speaker_matches(self.params.trigger_speaker, ev.speaker)
            and tagged.has_tag(self.params.trigger_tag)
            and not same_turn_satisfied
        ):
            remaining.append(_PendingObligation(trigger_seq=ev.seq, turns_elapsed=0))

        return (
            _RespondWithinKTurnsState(
                call_id=ev.call_id,
                pending=tuple(remaining),
                last_seq=ev.seq,
            ),
            tuple(violations),
        )

    def on_end(
        self, state: _RespondWithinKTurnsState | None
    ) -> tuple[Violation, ...]:
        if (
            state is None
            or not self.params.fail_if_call_ends
            or not state.pending
            or state.call_id is None
            or state.last_seq is None
        ):
            return ()

        return tuple(
            Violation(
                call_id=state.call_id,
                rule_id=self.rule.id,
                rule_type=self.rule.type,
                severity=self.rule.severity,
                evidence_span=EvidenceSpan(
                    seq_start=ob.trigger_seq, seq_end=state.last_seq
                ),
                message=(
                    f"Call ended with unresolved {self.params.trigger_tag!r}; "
                    f"expected {self.params.response_tag!r} within k={self.params.k} turn(s)"
                ),
                metadata={
                    "trigger_tag": self.params.trigger_tag,
                    "response_tag": self.params.response_tag,
                    "deadline_turns": self.params.k,
                    "turns_elapsed": ob.turns_elapsed,
                    "reason": "pending_at_call_end",
                },
            )
            for ob in state.pending
        )


@dataclass(frozen=True, slots=True)
class _AllowedHoursState:
    violated: bool = False


@dataclass(frozen=True, slots=True)
class AllowedHoursMonitor:
    """Enforces allowed local calling hours [start_time, end_time) per customer timezone.

    Emits at most one violation per call (on the first missing-timezone or out-of-window event).
    """

    rule: Rule
    params: AllowedHoursParams

    def initial_state(self) -> _AllowedHoursState:
        return _AllowedHoursState()

    def on_event(
        self, state: _AllowedHoursState | None, event: TaggedEvent | Event
    ) -> tuple[_AllowedHoursState, tuple[Violation, ...]]:
        st = self.initial_state() if state is None else state
        if st.violated:
            return st, ()

        ev = coerce_tagged_event(event).event
        tz_name = ev.customer_timezone(self.params.timezone_meta_key)
        if tz_name is None:
            tz_name = self.params.fallback_timezone

        if tz_name is None:
            if not self.params.require_timezone:
                return st, ()
            return (
                _AllowedHoursState(violated=True),
                (
                    Violation(
                        call_id=ev.call_id,
                        rule_id=self.rule.id,
                        rule_type=self.rule.type,
                        severity=self.rule.severity,
                        evidence_span=EvidenceSpan(seq_start=ev.seq, seq_end=ev.seq),
                        message=(
                            f"Missing required customer timezone in meta[{self.params.timezone_meta_key!r}]"
                        ),
                        metadata={"reason": "missing_timezone"},
                    ),
                ),
            )

        local_dt = ev.local_datetime(tz_name)
        sec_of_day = (
            local_dt.hour * 3600.0
            + local_dt.minute * 60.0
            + local_dt.second
            + local_dt.microsecond / 1_000_000.0
        )
        start_sec = self.params.start_minutes * 60.0
        end_sec = self.params.end_minutes * 60.0
        if not (start_sec <= sec_of_day < end_sec):
            return (
                _AllowedHoursState(violated=True),
                (
                    Violation(
                        call_id=ev.call_id,
                        rule_id=self.rule.id,
                        rule_type=self.rule.type,
                        severity=self.rule.severity,
                        evidence_span=EvidenceSpan(seq_start=ev.seq, seq_end=ev.seq),
                        message=(
                            f"Call event at {local_dt.strftime('%H:%M:%S')} ({tz_name}) "
                            f"is outside allowed window [{self.params.start_time}, {self.params.end_time})"
                        ),
                        metadata={
                            "local_time": local_dt.isoformat(),
                            "timezone": tz_name,
                            "allowed_window": f"{self.params.start_time}-{self.params.end_time}",
                        },
                    ),
                ),
            )

        return st, ()

    def on_end(self, state: _AllowedHoursState | None) -> tuple[Violation, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class ForbiddenPatternMonitor:
    """Detects forbidden regex matches passing all configured pattern validators."""

    rule: Rule
    params: ForbiddenPatternParams
    validator_fns: tuple[ValidatorFn, ...]

    def initial_state(self) -> None:
        return None

    def on_event(
        self, state: None, event: TaggedEvent | Event
    ) -> tuple[None, tuple[Violation, ...]]:
        ev = coerce_tagged_event(event).event
        if not _speaker_matches(self.params.speaker, ev.speaker):
            return None, ()

        violations: list[Violation] = []
        for match in self.params.compiled_pattern.finditer(ev.text):
            matched_text = match.group(0)
            if not all(fn(matched_text) for fn in self.validator_fns):
                continue
            span = EvidenceSpan(
                seq_start=ev.seq,
                seq_end=ev.seq,
                char_start=match.start(),
                char_end=match.end(),
            )
            evidence_text = (
                _redact_span(ev.text, match.start(), match.end())
                if self.params.redact_in_evidence
                else ev.text
            )
            violations.append(
                Violation(
                    call_id=ev.call_id,
                    rule_id=self.rule.id,
                    rule_type=self.rule.type,
                    severity=self.rule.severity,
                    evidence_span=span,
                    message=f"Forbidden pattern matched for rule {self.rule.id!r}",
                    evidence_text=evidence_text,
                    metadata={"validators": list(self.params.validators)},
                )
            )
        return None, tuple(violations)

    def on_end(self, state: None) -> tuple[Violation, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class SemanticMonitor:
    """Evaluates semantic policy rules over Layer A tag confidences."""

    rule: Rule
    params: SemanticParams

    def initial_state(self) -> None:
        return None

    def on_event(
        self, state: None, event: TaggedEvent | Event
    ) -> tuple[None, tuple[Violation, ...]]:
        tagged = coerce_tagged_event(event)
        ev = tagged.event
        if not _speaker_matches(self.params.speaker, ev.speaker):
            return None, ()

        conf = tagged.tags.get(self.params.tag)
        if conf is None or conf < self.params.min_confidence:
            return None, ()

        return (
            None,
            (
                Violation(
                    call_id=ev.call_id,
                    rule_id=self.rule.id,
                    rule_type=self.rule.type,
                    severity=self.rule.severity,
                    evidence_span=EvidenceSpan(seq_start=ev.seq, seq_end=ev.seq),
                    message=(
                        f"Semantic policy breach for tag {self.params.tag!r} "
                        f"(confidence={conf:.3f} >= {self.params.min_confidence:.3f})"
                    ),
                    evidence_text=ev.text,
                    confidence=conf,
                    metadata={
                        "tag": self.params.tag,
                        "tag_source": tagged.sources.get(self.params.tag, "unknown"),
                    },
                ),
            ),
        )

    def on_end(self, state: None) -> tuple[Violation, ...]:
        return ()


def _build_within_first_n_turns(rule: Rule) -> Monitor:
    assert isinstance(rule.params, WithinFirstNTurnsParams)
    return WithinFirstNTurnsMonitor(rule=rule, params=rule.params)


def _build_must_precede(rule: Rule) -> Monitor:
    assert isinstance(rule.params, MustPrecedeParams)
    return MustPrecedeMonitor(rule=rule, params=rule.params)


def _build_never_after(rule: Rule) -> Monitor:
    assert isinstance(rule.params, NeverAfterParams)
    return NeverAfterMonitor(rule=rule, params=rule.params)


def _build_respond_within_k_turns(rule: Rule) -> Monitor:
    assert isinstance(rule.params, RespondWithinKTurnsParams)
    return RespondWithinKTurnsMonitor(rule=rule, params=rule.params)


def _build_allowed_hours(rule: Rule) -> Monitor:
    assert isinstance(rule.params, AllowedHoursParams)
    return AllowedHoursMonitor(rule=rule, params=rule.params)


def _build_forbidden_pattern(rule: Rule) -> Monitor:
    assert isinstance(rule.params, ForbiddenPatternParams)
    fns = tuple(get_validator(name) for name in rule.params.validators)
    return ForbiddenPatternMonitor(rule=rule, params=rule.params, validator_fns=fns)


def _build_semantic(rule: Rule) -> Monitor:
    assert isinstance(rule.params, SemanticParams)
    return SemanticMonitor(rule=rule, params=rule.params)


_MONITOR_FACTORIES: dict[str, Callable[[Rule], Monitor]] = {
    "within_first_n_turns": _build_within_first_n_turns,
    "must_precede": _build_must_precede,
    "never_after": _build_never_after,
    "respond_within_k_turns": _build_respond_within_k_turns,
    "allowed_hours": _build_allowed_hours,
    "forbidden_pattern": _build_forbidden_pattern,
    "semantic": _build_semantic,
}


def compile_rule(rule: Rule) -> Monitor:
    """Compile a single validated Rule into a pure Layer B Monitor."""
    factory = _MONITOR_FACTORIES.get(rule.type)
    if factory is None:
        raise PolicyError(f"No monitor registered for rule type {rule.type!r}")
    return factory(rule)


def compile_policy(policy: Policy) -> tuple[Monitor, ...]:
    """Compile all enabled rules in a validated Policy into pure Layer B Monitors."""
    return tuple(compile_rule(rule) for rule in policy.rules if rule.enabled)
