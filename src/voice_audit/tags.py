"""Layer A to Layer B event tagging contracts.

Invariant: Every TaggedEvent wraps a validated Event with deterministic, finite unit-interval
tag confidences in [0.0, 1.0] and immutable mappings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

from voice_audit.models import Event


def _validate_tags(
    tags: Mapping[str, float], sources: Mapping[str, str]
) -> tuple[Mapping[str, float], Mapping[str, str]]:
    if not isinstance(tags, Mapping):
        raise TypeError(f"tags must be a mapping, got {type(tags).__name__}")
    if not isinstance(sources, Mapping):
        raise TypeError(f"sources must be a mapping, got {type(sources).__name__}")

    clean_tags: dict[str, float] = {}
    for tag, conf in tags.items():
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"tag name must be a non-empty str, got {tag!r}")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            raise TypeError(
                f"confidence for tag {tag!r} must be float/int (not bool), "
                f"got {type(conf).__name__}"
            )
        f = float(conf)
        if not math.isfinite(f) or not (0.0 <= f <= 1.0):
            raise ValueError(
                f"confidence for tag {tag!r} must be finite in [0.0, 1.0], got {conf!r}"
            )
        clean_tags[tag] = f

    clean_sources: dict[str, str] = {}
    for tag, src in sources.items():
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"source key must be a non-empty str, got {tag!r}")
        if not isinstance(src, str) or not src.strip():
            raise ValueError(f"source value for {tag!r} must be a non-empty str")
        clean_sources[tag] = src

    return MappingProxyType(clean_tags), MappingProxyType(clean_sources)


@dataclass(frozen=True, slots=True)
class TaggedEvent:
    """Immutable Event paired with Layer A intent tag confidence scores."""

    event: Event
    tags: Mapping[str, float] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.event, Event):
            raise TypeError(f"event must be an Event, got {type(self.event).__name__}")
        clean_tags, clean_sources = _validate_tags(self.tags, self.sources)
        object.__setattr__(self, "tags", clean_tags)
        object.__setattr__(self, "sources", clean_sources)

    def has_tag(self, tag: str, min_confidence: float = 0.5) -> bool:
        """Return True when tag confidence meets or exceeds min_confidence."""
        score = self.tags.get(tag)
        return score is not None and score >= min_confidence


def tagged_event(
    event: Event,
    *tags: str,
    confidences: Mapping[str, float] | None = None,
    source: str = "manual",
) -> TaggedEvent:
    """Construct a TaggedEvent from tag names and optional per-tag confidences."""
    merged: dict[str, float] = {tag: 1.0 for tag in tags}
    if confidences is not None:
        for tag, conf in confidences.items():
            merged[tag] = conf
    sources = {tag: source for tag in merged}
    return TaggedEvent(event=event, tags=merged, sources=sources)


def coerce_tagged_event(item: TaggedEvent | Event) -> TaggedEvent:
    """Normalize a TaggedEvent or raw Event (reading optional meta['tags']) into TaggedEvent."""
    if isinstance(item, TaggedEvent):
        return item
    if not isinstance(item, Event):
        raise TypeError(
            f"Expected TaggedEvent or Event, got {type(item).__name__}"
        )
    raw_tags = item.meta.get("tags")
    if raw_tags is None:
        return TaggedEvent(event=item)
    if isinstance(raw_tags, (list, tuple)):
        return tagged_event(item, *raw_tags, source="meta")
    if isinstance(raw_tags, Mapping):
        return TaggedEvent(
            event=item,
            tags=raw_tags,
            sources={k: "meta" for k in raw_tags},
        )
    raise TypeError(
        f"event.meta['tags'] must be a sequence or mapping, got {type(raw_tags).__name__}"
    )
