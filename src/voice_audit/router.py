"""Asymmetric Layer A routing pipeline with obligation verification and audit sampling.

Invariant:
1. Layer B monitors remain pure and unchanged; all asymmetric verification happens in
   Layer A before emitting verdicts.
2. Asymmetric error-direction handling:
   - Obligation tags (ai_disclosure, consent_notice, identity_verification,
     opt_out_honored, escalation_handoff): a missed tag produces a false "missing X"
     alarm. Before any "missing X" violation is emitted, candidate turns are verified
     via the calibrated classifier and, when provisional monitors still flag or scores
     fall in the uncertainty band, escalated to the Judge.
   - Prohibition/trigger tags (threat, unauthorized_promise, data_collection,
     account_disclosure, opt_out, escalation_request, sales_pitch, payment_request):
     a missed tag causes a missed violation, so DEV-tuned cost-weighted thresholds and
     uncertainty escalation bands bias toward catching uncertain breaches.
3. Fail-closed guarantee: any Judge parse or schema error sets `human_review_required=True`
   and never injects obligation tags or suppresses violations.
4. Seeded random audit sampling (default 1% of unflagged calls) uses a deterministic
   per-call hash so sampling is invariant to batching and sharding.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib

from voice_audit.annotator import LexiconAnnotator
from voice_audit.classifier import (
    ALL_INTENT_TAGS,
    CalibratedIntentClassifier,
    calibrated_to_layer_b_confidence,
)
from voice_audit.drift import (
    CusumConfig,
    DriftAlarm,
    compute_daily_rates,
    daily_records_from_events,
    detect_version_drift,
)
from voice_audit.estimator import MissRateEstimate, estimate_miss_rate
from voice_audit.judge import Judge, StubJudge
from voice_audit.models import Event, Violation
from voice_audit.monitors import Monitor, compile_policy
from voice_audit.policy import (
    MustPrecedeParams,
    NeverAfterParams,
    Policy,
    RespondWithinKTurnsParams,
    SemanticParams,
    WithinFirstNTurnsParams,
)
from voice_audit.sink import IdempotentViolationSink
from voice_audit.tags import TaggedEvent


def _deterministic_sample_hit(seed: int, call_id: str, rate: float) -> bool:
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.blake2b(f"{seed}:{call_id}".encode("utf-8"), digest_size=8).digest()
    unit = int.from_bytes(digest, "big") / float(1 << 64)
    return unit < rate


def _run_monitors_on_call(
    monitors: Sequence[Monitor],
    tagged_events: Sequence[TaggedEvent],
) -> tuple[Violation, ...]:
    sink = IdempotentViolationSink()
    states = [m.initial_state() for m in monitors]
    for tev in tagged_events:
        for idx, monitor in enumerate(monitors):
            next_st, emitted = monitor.on_event(states[idx], tev)
            states[idx] = next_st
            sink.emit_many(emitted)
    for idx, monitor in enumerate(monitors):
        sink.emit_many(monitor.on_end(states[idx]))
    return sink.violations()


def _order_events_by_call(events: Iterable[Event]) -> dict[str, list[Event]]:
    """Group events by call_id, deduplicate by (call_id, seq), and sort by seq."""
    by_call: dict[str, dict[int, Event]] = defaultdict(dict)
    for ev in events:
        if ev.seq not in by_call[ev.call_id]:
            by_call[ev.call_id][ev.seq] = ev
    return {
        cid: [seq_map[s] for s in sorted(seq_map)]
        for cid, seq_map in sorted(by_call.items())
    }


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Configuration for Layer A routing, judge escalation, and unflagged audit sampling."""

    seed: int = 42
    audit_sample_rate: float = 0.01
    judge_accept_threshold: float = 0.50
    confidence_level: float = 0.95
    cusum: CusumConfig = CusumConfig()

    def __post_init__(self) -> None:
        if not (0.0 <= self.audit_sample_rate <= 1.0):
            raise ValueError("audit_sample_rate must be in [0.0, 1.0]")
        if not (0.0 < self.judge_accept_threshold <= 1.0):
            raise ValueError("judge_accept_threshold must be in (0.0, 1.0]")


@dataclass(frozen=True, slots=True)
class RoutedCallOutcome:
    """Per-call routing, escalation, fail-closed, and audit-sampling summary."""

    call_id: str
    violations: tuple[Violation, ...]
    escalated_to_judge: bool
    human_review_required: bool
    sampled_for_audit: bool
    audit_miss_detected: bool
    judge_calls_made: int


@dataclass(frozen=True, slots=True)
class RoutedBatchSummary:
    """Batch audit result including violations, miss-rate estimate, and drift alarms."""

    violations: tuple[Violation, ...]
    call_outcomes: tuple[RoutedCallOutcome, ...]
    miss_rate_estimate: MissRateEstimate
    drift_alarms: tuple[DriftAlarm, ...]
    total_calls: int
    flagged_calls: int
    unflagged_calls: int
    escalated_calls: int
    human_review_calls: int
    total_judge_calls: int


class RoutedAuditPipeline:
    """Orchestrates Lexicon + CalibratedClassifier + Judge + pure Layer B monitors."""

    def __init__(
        self,
        policy: Policy,
        lexicon: LexiconAnnotator,
        classifier: CalibratedIntentClassifier | None = None,
        *,
        judge: Judge | None = None,
        audit_judge: Judge | None = None,
        config: RouterConfig | None = None,
    ) -> None:
        self.policy = policy
        self.monitors: tuple[Monitor, ...] = compile_policy(policy)
        self.lexicon = lexicon
        self.classifier = classifier
        self.judge: Judge = judge if judge is not None else StubJudge()
        self.audit_judge: Judge = audit_judge if audit_judge is not None else self.judge
        self.config = config if config is not None else RouterConfig()

    def _collect_escalation_targets(
        self,
        events: Sequence[Event],
        provisional_violations: Sequence[Violation],
        uncertain_by_idx: dict[int, set[str]],
    ) -> dict[int, set[str]]:
        """Map utterance index -> candidate tags requiring Judge verification."""
        targets: dict[int, set[str]] = {
            idx: set(tags) for idx, tags in uncertain_by_idx.items() if tags
        }

        for v in provisional_violations:
            rule = self.policy.get_rule(v.rule_id)
            params = rule.params
            if isinstance(params, WithinFirstNTurnsParams):
                # Obligation verification before emitting "missing ai_disclosure".
                agent_indices = [
                    i
                    for i, ev in enumerate(events)
                    if params.speaker == "any" or ev.speaker == params.speaker
                ]
                for i in agent_indices[: params.n]:
                    targets.setdefault(i, set()).add(params.tag)
            elif isinstance(params, MustPrecedeParams):
                # Verify prerequisite on turns up to target, and target tag on flagged turn.
                for i, ev in enumerate(events):
                    if ev.seq <= v.evidence_span.seq_end and ev.speaker == "agent":
                        targets.setdefault(i, set()).add(params.prerequisite_tag)
                    if ev.seq == v.evidence_span.seq_start:
                        targets.setdefault(i, set()).add(params.target_tag)
            elif isinstance(params, RespondWithinKTurnsParams):
                for i, ev in enumerate(events):
                    if v.evidence_span.seq_start <= ev.seq <= v.evidence_span.seq_end:
                        if params.trigger_speaker == "any" or ev.speaker == params.trigger_speaker:
                            targets.setdefault(i, set()).add(params.trigger_tag)
                        if params.response_speaker == "any" or ev.speaker == params.response_speaker:
                            targets.setdefault(i, set()).add(params.response_tag)
            elif isinstance(params, NeverAfterParams):
                for i, ev in enumerate(events):
                    if ev.seq == v.evidence_span.seq_start:
                        for ft in params.forbidden_tags:
                            targets.setdefault(i, set()).add(ft)
            elif isinstance(params, SemanticParams):
                for i, ev in enumerate(events):
                    if ev.seq == v.evidence_span.seq_start:
                        targets.setdefault(i, set()).add(params.tag)

        return targets

    def audit_call(
        self,
        events: Sequence[Event],
        *,
        precomputed_probs: Sequence[Mapping[str, float]] | None = None,
    ) -> RoutedCallOutcome:
        """Audit one call through Layer A (lexicon+classifier+judge) then pure Layer B."""
        if not events:
            return RoutedCallOutcome(
                call_id="",
                violations=(),
                escalated_to_judge=False,
                human_review_required=False,
                sampled_for_audit=False,
                audit_miss_detected=False,
                judge_calls_made=0,
            )

        call_id = events[0].call_id
        lex_tagged = [self.lexicon.annotate(ev) for ev in events]
        if precomputed_probs is not None:
            clf_probs_batch = list(precomputed_probs)
        elif self.classifier is not None:
            clf_probs_batch = self.classifier.predict_probabilities_batch(events)
        else:
            clf_probs_batch = [{} for _ in events]

        # Stage 1: Combine lexicon + classifier per utterance using DEV-calibrated thresholds.
        stage1_tags: list[dict[str, float]] = []
        stage1_sources: list[dict[str, str]] = []
        uncertain_by_idx: dict[int, set[str]] = {}

        for i, lex_tev in enumerate(lex_tagged):
            tags = dict(lex_tev.tags)
            sources = dict(lex_tev.sources)
            probs = clf_probs_batch[i]
            if self.classifier is not None:
                for tag, prob in probs.items():
                    spec = self.classifier.thresholds[tag]
                    if prob >= spec.accept_threshold:
                        mapped = calibrated_to_layer_b_confidence(
                            prob, spec.accept_threshold
                        )
                        prev = tags.get(tag, 0.0)
                        if tag not in tags or mapped > prev:
                            tags[tag] = max(prev, mapped)
                            sources[tag] = (
                                "lexicon+classifier"
                                if tag in lex_tev.tags
                                else "classifier"
                            )
                    elif spec.band_low <= prob < spec.band_high and tag not in tags:
                        uncertain_by_idx.setdefault(i, set()).add(tag)

            stage1_tags.append(tags)
            stage1_sources.append(sources)

        stage1_tevs = [
            TaggedEvent(event=events[i], tags=stage1_tags[i], sources=stage1_sources[i])
            for i in range(len(events))
        ]

        # Stage 2: Run provisional pure Layer B monitors (without emitting to sink yet).
        provisional_violations = _run_monitors_on_call(self.monitors, stage1_tevs)
        escalation_targets = self._collect_escalation_targets(
            events, provisional_violations, uncertain_by_idx
        )

        escalated = bool(escalation_targets)
        human_review = False
        judge_calls = 0

        # Stage 3: Verify uncertain / flagged utterances with Judge before final emission.
        verified_tags = [dict(t) for t in stage1_tags]
        verified_sources = [dict(s) for s in stage1_sources]

        for idx in sorted(escalation_targets):
            cand_tags = sorted(escalation_targets[idx])
            if not cand_tags:
                continue
            verdict = self.judge.judge_utterance(events[idx], cand_tags)
            judge_calls += 1
            if verdict.failed_closed or verdict.human_review_required:
                # Fail closed: flag for human review; never inject obligation tags or
                # suppress provisional violations.
                human_review = True
                continue

            for tag in cand_tags:
                j_score = verdict.tags.get(tag, 0.0)
                if j_score >= self.config.judge_accept_threshold:
                    verified_tags[idx][tag] = j_score
                    verified_sources[idx][tag] = verdict.source
                elif verified_sources[idx].get(tag) == "classifier":
                    # Judge overrode an uncertain/false classifier-only trigger.
                    verified_tags[idx].pop(tag, None)
                    verified_sources[idx].pop(tag, None)

        final_tevs = [
            TaggedEvent(event=events[i], tags=verified_tags[i], sources=verified_sources[i])
            for i in range(len(events))
        ]
        final_violations = _run_monitors_on_call(self.monitors, final_tevs)

        # Stage 4: Seeded random audit sampling on unflagged calls.
        sampled = False
        audit_miss = False
        if not final_violations:
            sampled = _deterministic_sample_hit(
                self.config.seed, call_id, self.config.audit_sample_rate
            )
            if sampled:
                audit_tevs: list[TaggedEvent] = []
                for ev in events:
                    if ev.speaker == "system":
                        audit_tevs.append(TaggedEvent(event=ev))
                        continue
                    averdict = self.audit_judge.judge_utterance(ev, ALL_INTENT_TAGS)
                    judge_calls += 1
                    if averdict.failed_closed or averdict.human_review_required:
                        human_review = True
                        audit_tevs.append(TaggedEvent(event=ev))
                        continue
                    a_tags = {
                        t: s
                        for t, s in averdict.tags.items()
                        if s >= self.config.judge_accept_threshold
                    }
                    a_srcs = {t: averdict.source for t in a_tags}
                    audit_tevs.append(TaggedEvent(event=ev, tags=a_tags, sources=a_srcs))
                audit_violations = _run_monitors_on_call(self.monitors, audit_tevs)
                audit_miss = len(audit_violations) > 0

        return RoutedCallOutcome(
            call_id=call_id,
            violations=final_violations,
            escalated_to_judge=escalated,
            human_review_required=human_review,
            sampled_for_audit=sampled,
            audit_miss_detected=audit_miss,
            judge_calls_made=judge_calls,
        )

    def audit_stream(self, events: Iterable[Event]) -> RoutedBatchSummary:
        """Audit an event stream, collect miss-rate Wilson bounds, and run CUSUM drift."""
        ordered_list = list(events)
        calls_map = _order_events_by_call(ordered_list)

        # Batch-vectorize TF-IDF + classifier scoring once across all ordered events.
        flat_events: list[Event] = []
        call_slices: dict[str, slice] = {}
        cursor = 0
        for cid in sorted(calls_map):
            cevs = calls_map[cid]
            flat_events.extend(cevs)
            call_slices[cid] = slice(cursor, cursor + len(cevs))
            cursor += len(cevs)

        all_probs = (
            self.classifier.predict_probabilities_batch(flat_events)
            if self.classifier is not None and flat_events
            else []
        )

        sink = IdempotentViolationSink()
        outcomes: list[RoutedCallOutcome] = []
        violated_call_ids: set[str] = set()

        for cid in sorted(calls_map):
            sl = call_slices[cid]
            probs_slice = all_probs[sl] if all_probs else None
            outcome = self.audit_call(calls_map[cid], precomputed_probs=probs_slice)
            outcomes.append(outcome)
            if outcome.violations:
                violated_call_ids.add(cid)
                sink.emit_many(outcome.violations)

        total_calls = len(outcomes)
        flagged_calls = sum(1 for o in outcomes if o.violations)
        unflagged_calls = total_calls - flagged_calls
        escalated_calls = sum(1 for o in outcomes if o.escalated_to_judge)
        human_review_calls = sum(1 for o in outcomes if o.human_review_required)
        audited_unflagged = sum(1 for o in outcomes if o.sampled_for_audit)
        audited_misses = sum(1 for o in outcomes if o.audit_miss_detected)
        total_judge_calls = sum(o.judge_calls_made for o in outcomes)

        miss_est = estimate_miss_rate(
            audited_total=audited_unflagged,
            audited_violations=audited_misses,
            total_calls=total_calls,
            unflagged_calls=unflagged_calls,
            confidence_level=self.config.confidence_level,
        )

        daily_recs = daily_records_from_events(ordered_list, violated_call_ids)
        daily_points = compute_daily_rates(daily_recs)
        alarms = detect_version_drift(daily_points, config=self.config.cusum)

        return RoutedBatchSummary(
            violations=sink.violations(),
            call_outcomes=tuple(outcomes),
            miss_rate_estimate=miss_est,
            drift_alarms=alarms,
            total_calls=total_calls,
            flagged_calls=flagged_calls,
            unflagged_calls=unflagged_calls,
            escalated_calls=escalated_calls,
            human_review_calls=human_review_calls,
            total_judge_calls=total_judge_calls,
        )
