"""Pattern and field validators referenced by declarative policy rules.

Invariant: Every registered validator is a pure, deterministic predicate over strings
that validates its input type strictly and returns a boolean without side effects.
"""

from __future__ import annotations

from typing import Callable

ValidatorFn = Callable[[str], bool]

_MIN_PAN_LENGTH = 13
_MAX_PAN_LENGTH = 19


def luhn_check(candidate: str) -> bool:
    """Return True if candidate is a valid 13-19 digit Luhn sequence (spaces/hyphens allowed).

    Rejects non-digit characters (other than spaces/hyphens), lengths outside [13, 19],
    and trivial all-zero sequences.
    """
    if not isinstance(candidate, str):
        raise TypeError(f"candidate must be a str, got {type(candidate).__name__}")

    cleaned = candidate.replace(" ", "").replace("-", "")
    if not cleaned.isascii() or not cleaned.isdigit():
        return False
    if not (_MIN_PAN_LENGTH <= len(cleaned) <= _MAX_PAN_LENGTH):
        return False
    if set(cleaned) == {"0"}:
        return False

    total = 0
    for idx, ch in enumerate(reversed(cleaned)):
        digit = ord(ch) - 48
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


VALIDATOR_REGISTRY: dict[str, ValidatorFn] = {
    "luhn": luhn_check,
}


def get_validator(name: str) -> ValidatorFn:
    """Resolve a registered validator by name or raise ValueError."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("validator name must be a non-empty str")
    try:
        return VALIDATOR_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(VALIDATOR_REGISTRY))
        raise ValueError(
            f"Unknown pattern validator {name!r}; available validators: [{available}]"
        ) from exc
