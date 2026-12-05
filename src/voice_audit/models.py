"""Validated core domain models for call transcript events and policy violations.

Invariant: Every Event, EvidenceSpan, and Violation enforces strict type and domain
validation at construction time, and every Violation receives an order-independent,
deterministic SHA-256 violation_id derived solely from (call_id, rule_id, evidence_span).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

VALID_SPEAKERS: frozenset[str] = frozenset({"agent", "customer", "system"})
VALID_SEVERITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})
VALID_RULE_TYPES: frozenset[str] = frozenset(
    {
        "within_first_n_turns",
        "must_precede",
        "never_after",
        "respond_within_k_turns",
        "allowed_hours",
        "forbidden_pattern",
        "semantic",
    }
)

_REQUIRED_EVENT_KEYS: frozenset[str] = frozenset(
    {"call_id", "seq", "ts", "speaker", "text", "meta"}
)
_REQUIRED_SPAN_KEYS: frozenset[str] = frozenset({"seq_start", "seq_end"})
_ALLOWED_SPAN_KEYS: frozenset[str] = frozenset(
    {"seq_start", "seq_end", "char_start", "char_end"}
)
_REQUIRED_VIOLATION_KEYS: frozenset[str] = frozenset(
    {"call_id", "rule_id", "rule_type", "severity", "evidence_span", "message"}
)
_ALLOWED_VIOLATION_KEYS: frozenset[str] = _REQUIRED_VIOLATION_KEYS | frozenset(
    {"evidence_text", "confidence", "metadata", "violation_id"}
)

_BOOL_META_KEYS: frozenset[str] = frozenset(
    {"consent", "recording_consent", "consent_granted", "verified", "identity_verified"}
)
_STR_META_KEYS: frozenset[str] = frozenset({"agent_id", "agent_version"})
_TZ_META_KEYS: frozenset[str] = frozenset({"customer_timezone", "timezone"})


def _require_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a str, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: object, field_name: str) -> str:
    s = _require_str(value, field_name)
    if not s.strip():
        raise ValueError(f"{field_name} must be a non-empty str")
    return s


def _require_non_neg_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an int (not bool), got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _require_unit_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a float or int (not bool), got {type(value).__name__}"
        )
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {f}")
    return f


def _parse_timestamp(value: object, field_name: str = "ts") -> float:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must not be a bool")
    if isinstance(value, (int, float)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        if f < 0.0:
            raise ValueError(f"{field_name} must be >= 0.0, got {f}")
        return f
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{field_name} datetime must be timezone-aware")
        f = value.timestamp()
        if f < 0.0:
            raise ValueError(f"{field_name} must be >= 0.0, got {f}")
        return f
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} string must be non-empty")
        try:
            dt = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a valid ISO-8601 timestamp: {value!r}"
            ) from exc
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(
                f"{field_name} ISO-8601 timestamp must include timezone offset or 'Z'"
            )
        f = dt.timestamp()
        if f < 0.0:
            raise ValueError(f"{field_name} must be >= 0.0, got {f}")
        return f
    raise TypeError(
        f"{field_name} must be float, int, aware datetime, or aware ISO-8601 str, "
        f"got {type(value).__name__}"
    )


def _freeze_json_value(value: object, path: str) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite float, got {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item, f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k:
                raise TypeError(f"{path} dict keys must be non-empty str, got {k!r}")
            frozen[k] = _freeze_json_value(v, f"{path}.{k}")
        return MappingProxyType(frozen)
    raise TypeError(f"{path} has non-JSON-serializable type {type(value).__name__}")


def _unfreeze_json_value(value: object) -> Any:
    if isinstance(value, Mapping):
        return {k: _unfreeze_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json_value(item) for item in value]
    return value


def _validate_meta(meta: object, field_name: str = "meta") -> Mapping[str, Any]:
    if not isinstance(meta, Mapping):
        raise TypeError(f"{field_name} must be a mapping/dict, got {type(meta).__name__}")

    cleaned: dict[str, Any] = {}
    for k, v in meta.items():
        if not isinstance(k, str) or not k.strip():
            raise TypeError(f"{field_name} keys must be non-empty str, got {k!r}")
        if k in _BOOL_META_KEYS:
            if not isinstance(v, bool):
                raise TypeError(
                    f"{field_name}[{k!r}] must be a bool, got {type(v).__name__}"
                )
        elif k in _STR_META_KEYS:
            _require_non_empty_str(v, f"{field_name}[{k!r}]")
        elif k in _TZ_META_KEYS:
            tz_name = _require_non_empty_str(v, f"{field_name}[{k!r}]")
            try:
                ZoneInfo(tz_name)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(
                    f"{field_name}[{k!r}] must be a valid IANA timezone, got {tz_name!r}"
                ) from exc
        cleaned[k] = _freeze_json_value(v, f"{field_name}[{k!r}]")

    if "customer_timezone" in cleaned and "timezone" in cleaned:
        if cleaned["customer_timezone"] != cleaned["timezone"]:
            raise ValueError(
                f"{field_name} has conflicting 'customer_timezone' and 'timezone' values"
            )

    return MappingProxyType(cleaned)


@dataclass(frozen=True, slots=True)
class Event:
    """Immutable, strictly validated transcript or lifecycle event from a voice call."""

    call_id: str
    seq: int
    ts: float
    speaker: str
    text: str
    meta: Mapping[str, Any]

    def __post_init__(self) -> None:
        call_id = _require_non_empty_str(self.call_id, "call_id")
        seq = _require_non_neg_int(self.seq, "seq")
        ts = _parse_timestamp(self.ts, "ts")
        speaker = _require_non_empty_str(self.speaker, "speaker")
        if speaker not in VALID_SPEAKERS:
            allowed = ", ".join(sorted(VALID_SPEAKERS))
            raise ValueError(f"speaker must be one of [{allowed}], got {speaker!r}")
        text = _require_str(self.text, "text")
        meta = _validate_meta(self.meta, "meta")

        object.__setattr__(self, "call_id", call_id)
        object.__setattr__(self, "seq", seq)
        object.__setattr__(self, "ts", ts)
        object.__setattr__(self, "speaker", speaker)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "meta", meta)

    @property
    def timestamp_utc(self) -> datetime:
        """Return event timestamp as a UTC-aware datetime."""
        return datetime.fromtimestamp(self.ts, tz=timezone.utc)

    def customer_timezone(self, key: str = "customer_timezone") -> str | None:
        """Return configured customer timezone name if present in meta."""
        val = self.meta.get(key)
        if val is None and key == "customer_timezone":
            val = self.meta.get("timezone")
        return val if isinstance(val, str) else None

    def local_datetime(self, tz_name: str | None = None) -> datetime:
        """Convert event timestamp into the customer's or supplied IANA timezone."""
        resolved = tz_name if tz_name is not None else self.customer_timezone()
        if resolved is None:
            raise ValueError("No timezone available in event.meta or tz_name argument")
        return datetime.fromtimestamp(self.ts, tz=ZoneInfo(resolved))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> Event:
        """Parse and strictly validate an Event from a JSONL dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Event payload must be a mapping, got {type(data).__name__}")
        missing = _REQUIRED_EVENT_KEYS - data.keys()
        if missing:
            raise ValueError(f"Missing required Event fields: {sorted(missing)}")
        if strict:
            extra = set(data.keys()) - _REQUIRED_EVENT_KEYS
            if extra:
                raise ValueError(f"Unknown Event fields: {sorted(extra)}")
        return cls(
            call_id=data["call_id"],
            seq=data["seq"],
            ts=data["ts"],
            speaker=data["speaker"],
            text=data["text"],
            meta=data["meta"],
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize Event into a JSON-compatible dictionary."""
        return {
            "call_id": self.call_id,
            "seq": self.seq,
            "ts": self.ts,
            "speaker": self.speaker,
            "text": self.text,
            "meta": _unfreeze_json_value(self.meta),
        }


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    """Exact sequence (and optional character) span pinpointing rule violation evidence."""

    seq_start: int
    seq_end: int
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        seq_start = _require_non_neg_int(self.seq_start, "seq_start")
        seq_end = _require_non_neg_int(self.seq_end, "seq_end")
        if seq_end < seq_start:
            raise ValueError(
                f"seq_end ({seq_end}) must be >= seq_start ({seq_start})"
            )

        if (self.char_start is None) != (self.char_end is None):
            raise ValueError(
                "char_start and char_end must either both be None or both be ints"
            )
        char_start: int | None = None
        char_end: int | None = None
        if self.char_start is not None and self.char_end is not None:
            char_start = _require_non_neg_int(self.char_start, "char_start")
            char_end = _require_non_neg_int(self.char_end, "char_end")
            if char_end < char_start:
                raise ValueError(
                    f"char_end ({char_end}) must be >= char_start ({char_start})"
                )

        object.__setattr__(self, "seq_start", seq_start)
        object.__setattr__(self, "seq_end", seq_end)
        object.__setattr__(self, "char_start", char_start)
        object.__setattr__(self, "char_end", char_end)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> EvidenceSpan:
        """Parse and strictly validate an EvidenceSpan from a mapping."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"EvidenceSpan payload must be a mapping, got {type(data).__name__}"
            )
        missing = _REQUIRED_SPAN_KEYS - data.keys()
        if missing:
            raise ValueError(f"Missing required EvidenceSpan fields: {sorted(missing)}")
        if strict:
            extra = set(data.keys()) - _ALLOWED_SPAN_KEYS
            if extra:
                raise ValueError(f"Unknown EvidenceSpan fields: {sorted(extra)}")
        return cls(
            seq_start=data["seq_start"],
            seq_end=data["seq_end"],
            char_start=data.get("char_start"),
            char_end=data.get("char_end"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvidenceSpan into a JSON-compatible dictionary."""
        return {
            "seq_start": self.seq_start,
            "seq_end": self.seq_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


def compute_violation_id(
    call_id: str, rule_id: str, evidence_span: EvidenceSpan
) -> str:
    """Compute a deterministic SHA-256 violation ID from (call_id, rule_id, evidence_span)."""
    cid = _require_non_empty_str(call_id, "call_id")
    rid = _require_non_empty_str(rule_id, "rule_id")
    if not isinstance(evidence_span, EvidenceSpan):
        raise TypeError(
            f"evidence_span must be EvidenceSpan, got {type(evidence_span).__name__}"
        )
    payload = json.dumps(
        [
            cid,
            rid,
            evidence_span.seq_start,
            evidence_span.seq_end,
            evidence_span.char_start,
            evidence_span.char_end,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class Violation:
    """Immutable, strictly validated policy violation verdict with deterministic ID."""

    call_id: str
    rule_id: str
    rule_type: str
    severity: str
    evidence_span: EvidenceSpan
    message: str
    evidence_text: str = ""
    confidence: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    violation_id: str | None = None

    def __post_init__(self) -> None:
        call_id = _require_non_empty_str(self.call_id, "call_id")
        rule_id = _require_non_empty_str(self.rule_id, "rule_id")
        rule_type = _require_non_empty_str(self.rule_type, "rule_type")
        if rule_type not in VALID_RULE_TYPES:
            allowed_types = ", ".join(sorted(VALID_RULE_TYPES))
            raise ValueError(
                f"rule_type must be one of [{allowed_types}], got {rule_type!r}"
            )
        severity = _require_non_empty_str(self.severity, "severity")
        if severity not in VALID_SEVERITIES:
            allowed_sev = ", ".join(sorted(VALID_SEVERITIES))
            raise ValueError(
                f"severity must be one of [{allowed_sev}], got {severity!r}"
            )
        if not isinstance(self.evidence_span, EvidenceSpan):
            raise TypeError(
                f"evidence_span must be an EvidenceSpan, got {type(self.evidence_span).__name__}"
            )
        message = _require_non_empty_str(self.message, "message")
        evidence_text = _require_str(self.evidence_text, "evidence_text")
        confidence = _require_unit_float(self.confidence, "confidence")
        metadata = _validate_meta(self.metadata, "metadata")

        if self.violation_id is None:
            resolved_id = compute_violation_id(call_id, rule_id, self.evidence_span)
        else:
            resolved_id = _require_non_empty_str(self.violation_id, "violation_id")

        object.__setattr__(self, "call_id", call_id)
        object.__setattr__(self, "rule_id", rule_id)
        object.__setattr__(self, "rule_type", rule_type)
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "message", message)
        object.__setattr__(self, "evidence_text", evidence_text)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "violation_id", resolved_id)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict: bool = True) -> Violation:
        """Parse and strictly validate a Violation from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Violation payload must be a mapping, got {type(data).__name__}"
            )
        missing = _REQUIRED_VIOLATION_KEYS - data.keys()
        if missing:
            raise ValueError(f"Missing required Violation fields: {sorted(missing)}")
        if strict:
            extra = set(data.keys()) - _ALLOWED_VIOLATION_KEYS
            if extra:
                raise ValueError(f"Unknown Violation fields: {sorted(extra)}")

        span_raw = data["evidence_span"]
        span = (
            span_raw
            if isinstance(span_raw, EvidenceSpan)
            else EvidenceSpan.from_dict(span_raw, strict=strict)
        )

        kwargs: dict[str, Any] = {
            "call_id": data["call_id"],
            "rule_id": data["rule_id"],
            "rule_type": data["rule_type"],
            "severity": data["severity"],
            "evidence_span": span,
            "message": data["message"],
        }
        if "evidence_text" in data:
            kwargs["evidence_text"] = data["evidence_text"]
        if "confidence" in data:
            kwargs["confidence"] = data["confidence"]
        if "metadata" in data:
            kwargs["metadata"] = data["metadata"]
        if "violation_id" in data:
            # Reject explicit None while allowing omission to auto-compute.
            kwargs["violation_id"] = _require_non_empty_str(
                data["violation_id"], "violation_id"
            )
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Violation into a JSON-compatible dictionary."""
        return {
            "violation_id": self.violation_id,
            "call_id": self.call_id,
            "rule_id": self.rule_id,
            "rule_type": self.rule_type,
            "severity": self.severity,
            "evidence_span": self.evidence_span.to_dict(),
            "message": self.message,
            "evidence_text": self.evidence_text,
            "confidence": self.confidence,
            "metadata": _unfreeze_json_value(self.metadata),
        }
