"""Per-agent_version daily violation rate tracking and CUSUM drift detection.

Invariant: Daily violation rates are aggregated deterministically by (agent_version, UTC date)
from event timestamps (never wall-clock time), and one-sided upper CUSUM runs per
agent_version independently so one version's regression never contaminates another's state.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
import math

from voice_audit.models import Event


@dataclass(frozen=True, slots=True)
class DailyRatePoint:
    """Aggregated daily call volume and violation rate for one agent_version."""

    agent_version: str
    day: date
    total_calls: int
    violating_calls: int
    violation_rate: float


@dataclass(frozen=True, slots=True)
class CusumConfig:
    """One-sided upper CUSUM parameters for detecting upward violation-rate shifts."""

    baseline_rate: float = 0.02
    allowance_k: float = 0.015
    threshold_h: float = 0.05
    min_daily_calls: int = 20

    def __post_init__(self) -> None:
        if not math.isfinite(self.baseline_rate) or not (0.0 <= self.baseline_rate <= 1.0):
            raise ValueError("baseline_rate must be in [0.0, 1.0]")
        if not math.isfinite(self.allowance_k) or self.allowance_k < 0.0:
            raise ValueError("allowance_k must be >= 0.0")
        if not math.isfinite(self.threshold_h) or self.threshold_h <= 0.0:
            raise ValueError("threshold_h must be > 0.0")
        if self.min_daily_calls < 1:
            raise ValueError("min_daily_calls must be >= 1")


@dataclass(frozen=True, slots=True)
class DriftAlarm:
    """CUSUM drift alarm emitted when an agent_version exceeds threshold_h."""

    agent_version: str
    day: date
    violation_rate: float
    baseline_rate: float
    cusum_score: float
    total_calls: int
    violating_calls: int


def compute_daily_rates(
    call_records: Iterable[tuple[str, date, bool]],
) -> tuple[DailyRatePoint, ...]:
    """Aggregate (agent_version, day, has_violation) records into sorted DailyRatePoints."""
    counts: dict[tuple[str, date], list[int]] = defaultdict(lambda: [0, 0])
    for version, day, has_violation in call_records:
        key = (version, day)
        counts[key][0] += 1
        if has_violation:
            counts[key][1] += 1

    points: list[DailyRatePoint] = []
    for (version, day), (total, violating) in sorted(counts.items()):
        rate = violating / total if total > 0 else 0.0
        points.append(
            DailyRatePoint(
                agent_version=version,
                day=day,
                total_calls=total,
                violating_calls=violating,
                violation_rate=rate,
            )
        )
    return tuple(points)


def daily_records_from_events(
    events: Iterable[Event], violated_call_ids: set[str]
) -> list[tuple[str, date, bool]]:
    """Derive per-call (agent_version, UTC day, has_violation) tuples from an Event stream."""
    call_info: dict[str, tuple[str, date]] = {}
    for ev in events:
        if ev.call_id not in call_info:
            version = str(ev.meta.get("agent_version", "unknown"))
            call_info[ev.call_id] = (version, ev.timestamp_utc.date())
    return [
        (version, day, cid in violated_call_ids)
        for cid, (version, day) in sorted(call_info.items())
    ]


def detect_version_drift(
    daily_points: Iterable[DailyRatePoint],
    config: CusumConfig | None = None,
) -> tuple[DriftAlarm, ...]:
    """Run one-sided upper CUSUM per agent_version and return triggered DriftAlarms."""
    cfg = config if config is not None else CusumConfig()
    by_version: dict[str, list[DailyRatePoint]] = defaultdict(list)
    for pt in daily_points:
        by_version[pt.agent_version].append(pt)

    alarms: list[DriftAlarm] = []
    for version in sorted(by_version):
        pts = sorted(by_version[version], key=lambda p: p.day)
        cusum = 0.0
        for pt in pts:
            if pt.total_calls < cfg.min_daily_calls:
                continue
            cusum = max(0.0, cusum + (pt.violation_rate - cfg.baseline_rate - cfg.allowance_k))
            if cusum >= cfg.threshold_h:
                alarms.append(
                    DriftAlarm(
                        agent_version=version,
                        day=pt.day,
                        violation_rate=pt.violation_rate,
                        baseline_rate=cfg.baseline_rate,
                        cusum_score=cusum,
                        total_calls=pt.total_calls,
                        violating_calls=pt.violating_calls,
                    )
                )
    return tuple(alarms)
