"""Idempotent violation sink keyed by deterministic violation_id.

Invariant: Inserting the same Violation (or distinct Violation instances sharing the
same violation_id) any number of times yields a single deduplicated record, and
violations() returns records in a canonical, shard-order-independent sort order.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
from typing import TextIO

from voice_audit.models import Violation


def _canonical_sort_key(v: Violation) -> tuple[str, int, int, int, int, str, str]:
    span = v.evidence_span
    return (
        v.call_id,
        span.seq_start,
        span.seq_end,
        -1 if span.char_start is None else span.char_start,
        -1 if span.char_end is None else span.char_end,
        v.rule_id,
        v.violation_id or "",
    )


class IdempotentViolationSink:
    """In-memory idempotent store keyed by Violation.violation_id."""

    def __init__(self) -> None:
        self._by_id: dict[str, Violation] = {}

    def emit(self, violation: Violation) -> bool:
        """Store violation if its violation_id is unseen; return True if newly inserted."""
        if not isinstance(violation, Violation):
            raise TypeError(
                f"violation must be a Violation, got {type(violation).__name__}"
            )
        vid = violation.violation_id
        if not vid:
            raise ValueError("violation.violation_id must be non-empty")
        if vid in self._by_id:
            return False
        self._by_id[vid] = violation
        return True

    def emit_many(self, violations: Iterable[Violation]) -> int:
        """Insert multiple violations idempotently; return count newly inserted."""
        inserted = 0
        for v in violations:
            if self.emit(v):
                inserted += 1
        return inserted

    def __len__(self) -> int:
        return len(self._by_id)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Violation):
            return (item.violation_id or "") in self._by_id
        if isinstance(item, str):
            return item in self._by_id
        return False

    def get(self, violation_id: str) -> Violation | None:
        """Lookup a violation by ID."""
        return self._by_id.get(violation_id)

    def violations(self) -> tuple[Violation, ...]:
        """Return all unique violations in deterministic canonical order."""
        return tuple(sorted(self._by_id.values(), key=_canonical_sort_key))


def format_violations_jsonl(violations: Iterable[Violation]) -> str:
    """Serialize violations into canonical JSONL lines."""
    lines = [
        json.dumps(v.to_dict(), sort_keys=True, separators=(",", ":"))
        for v in violations
    ]
    return ("\n".join(lines) + "\n") if lines else ""


def write_violations_jsonl(
    violations: Iterable[Violation], destination: Path | TextIO
) -> int:
    """Write violations as JSONL to a file path or open text stream; return line count."""
    items = list(violations)
    payload = format_violations_jsonl(items)
    if isinstance(destination, Path):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload, encoding="utf-8")
    else:
        destination.write(payload)
    return len(items)
