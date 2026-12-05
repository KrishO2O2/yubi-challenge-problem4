"""Miss-rate estimator over randomly audited unflagged calls with Wilson confidence bounds.

Invariant: Computes exact binomial Wilson score intervals (including clean boundary handling
for 0 observed misses or small sample counts) and scales unflagged miss-rate bounds to
implied missed violating calls per 100,000 total calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist


@dataclass(frozen=True, slots=True)
class WilsonInterval:
    """Binomial proportion estimate with Wilson score confidence interval."""

    point: float
    low: float
    high: float
    successes: int
    total: int
    confidence_level: float


def wilson_interval(
    successes: int, total: int, confidence_level: float = 0.95
) -> WilsonInterval:
    """Compute the two-sided Wilson score confidence interval for successes / total."""
    if isinstance(successes, bool) or not isinstance(successes, int) or successes < 0:
        raise ValueError(f"successes must be int >= 0, got {successes!r}")
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be int >= 0, got {total!r}")
    if successes > total:
        raise ValueError(f"successes ({successes}) cannot exceed total ({total})")
    if not (0.0 < confidence_level < 1.0) or not math.isfinite(confidence_level):
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level!r}"
        )

    if total == 0:
        return WilsonInterval(
            point=0.0,
            low=0.0,
            high=1.0,
            successes=0,
            total=0,
            confidence_level=confidence_level,
        )

    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence_level) / 2.0)
    z2 = z * z
    n = float(total)
    p_hat = successes / n

    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom

    return WilsonInterval(
        point=p_hat,
        low=max(0.0, center - half),
        high=min(1.0, center + half),
        successes=successes,
        total=total,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True, slots=True)
class MissRateEstimate:
    """Estimated unflagged violation rate and implied missed violations per 100k calls."""

    total_calls: int
    unflagged_calls: int
    audited_unflagged_calls: int
    missed_violations_found: int
    unflagged_miss_rate: WilsonInterval
    implied_missed_per_100k: float
    implied_missed_low_100k: float
    implied_missed_high_100k: float


def estimate_miss_rate(
    *,
    audited_total: int,
    audited_violations: int,
    total_calls: int,
    unflagged_calls: int,
    confidence_level: float = 0.95,
) -> MissRateEstimate:
    """Estimate missed violation rate among unflagged calls and scale per 100k total calls."""
    if total_calls < 0 or unflagged_calls < 0 or unflagged_calls > total_calls:
        raise ValueError(
            f"Invalid call counts: total_calls={total_calls}, unflagged_calls={unflagged_calls}"
        )

    ci = wilson_interval(
        successes=audited_violations,
        total=audited_total,
        confidence_level=confidence_level,
    )
    unflagged_fraction = (unflagged_calls / total_calls) if total_calls > 0 else 0.0
    scale = 100_000.0 * unflagged_fraction
    return MissRateEstimate(
        total_calls=total_calls,
        unflagged_calls=unflagged_calls,
        audited_unflagged_calls=audited_total,
        missed_violations_found=audited_violations,
        unflagged_miss_rate=ci,
        implied_missed_per_100k=ci.point * scale,
        implied_missed_low_100k=ci.low * scale,
        implied_missed_high_100k=ci.high * scale,
    )
