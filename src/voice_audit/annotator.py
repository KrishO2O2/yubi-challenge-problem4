"""Config-driven YAML lexicon annotator (Layer A baseline).

Invariant: Tag matching rules, phrases, regexes, and speaker filters live exclusively
in validated YAML configuration and produce deterministic TaggedEvent outputs without
globals, wall-clock access, or hardcoded phrase tables.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Protocol

import yaml

from voice_audit.models import VALID_SPEAKERS, Event
from voice_audit.tags import TaggedEvent

_SPEAKER_FILTERS: frozenset[str] = VALID_SPEAKERS | frozenset({"any"})
_REQUIRED_ROOT_KEYS: frozenset[str] = frozenset({"version", "lexicon_id", "tags"})
_ALLOWED_ROOT_KEYS: frozenset[str] = _REQUIRED_ROOT_KEYS | frozenset({"description"})
_ALLOWED_TAG_KEYS: frozenset[str] = frozenset(
    {"speakers", "phrases", "patterns", "negative_patterns", "confidence"}
)


class LexiconError(ValueError):
    """Raised when a lexicon YAML config fails schema or regex validation."""


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader subclass that rejects duplicate mapping keys."""


def _construct_mapping_strict(
    loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, Hashable):
            raise LexiconError(
                f"Unhashable YAML mapping key at line {key_node.start_mark.line + 1}"
            )
        if key in mapping:
            raise LexiconError(
                f"Duplicate YAML mapping key {key!r} at line {key_node.start_mark.line + 1}"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_strict,
)


def _compile_phrase(phrase: str) -> re.Pattern[str]:
    tokens = phrase.strip().split()
    escaped = r"\s+".join(re.escape(tok) for tok in tokens)
    prefix = r"(?<!\w)" if tokens[0][0].isalnum() or tokens[0][0] == "_" else ""
    suffix = r"(?!\w)" if tokens[-1][-1].isalnum() or tokens[-1][-1] == "_" else ""
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _req_non_empty_str(val: object, path: str) -> str:
    if not isinstance(val, str):
        raise LexiconError(f"{path} must be a str, got {type(val).__name__}")
    if not val.strip():
        raise LexiconError(f"{path} must be a non-empty str")
    return val


def _req_str_tuple(val: object, path: str) -> tuple[str, ...]:
    if not isinstance(val, list):
        raise LexiconError(f"{path} must be a list of strings, got {type(val).__name__}")
    items: list[str] = []
    for idx, item in enumerate(val):
        items.append(_req_non_empty_str(item, f"{path}[{idx}]"))
    return tuple(items)


@dataclass(frozen=True, slots=True)
class TagLexiconSpec:
    """Compiled phrase and regex matchers for a single intent tag."""

    tag: str
    speakers: frozenset[str]
    phrases: tuple[str, ...]
    patterns: tuple[str, ...]
    negative_patterns: tuple[str, ...]
    confidence: float
    compiled_matchers: tuple[re.Pattern[str], ...]
    compiled_negatives: tuple[re.Pattern[str], ...]

    def match_score(self, speaker: str, text: str) -> float | None:
        """Return confidence score if speaker and text match, otherwise None."""
        if "any" not in self.speakers and speaker not in self.speakers:
            return None
        for neg in self.compiled_negatives:
            if neg.search(text):
                return None
        hits = sum(1 for pat in self.compiled_matchers if pat.search(text))
        if hits == 0:
            return None
        # Deterministic saturating boost for multiple corroborating matches.
        boost = min(0.10, 0.03 * (hits - 1))
        return min(1.0, self.confidence + boost)


@dataclass(frozen=True, slots=True)
class LexiconConfig:
    """Validated collection of per-tag lexicon matchers loaded from YAML."""

    version: str
    lexicon_id: str
    specs: tuple[TagLexiconSpec, ...]
    description: str = ""


def parse_lexicon(raw_data: object) -> LexiconConfig:
    """Validate an already-parsed lexicon YAML mapping."""
    if not isinstance(raw_data, Mapping):
        raise LexiconError(
            f"Lexicon root must be a YAML mapping, got {type(raw_data).__name__}"
        )
    missing = _REQUIRED_ROOT_KEYS - raw_data.keys()
    if missing:
        raise LexiconError(f"Lexicon missing required field(s): {sorted(missing)}")
    extra = set(raw_data.keys()) - _ALLOWED_ROOT_KEYS
    if extra:
        raise LexiconError(f"Lexicon has unknown field(s): {sorted(extra)}")

    version = _req_non_empty_str(raw_data["version"], "lexicon.version")
    lexicon_id = _req_non_empty_str(raw_data["lexicon_id"], "lexicon.lexicon_id")
    desc_raw = raw_data.get("description", "")
    if not isinstance(desc_raw, str):
        raise LexiconError(
            f"lexicon.description must be a str, got {type(desc_raw).__name__}"
        )

    tags_raw = raw_data["tags"]
    if not isinstance(tags_raw, Mapping) or len(tags_raw) == 0:
        raise LexiconError("lexicon.tags must be a non-empty mapping of tag specs")

    specs: list[TagLexiconSpec] = []
    for tag_name, spec_raw in tags_raw.items():
        tag = _req_non_empty_str(tag_name, "lexicon.tags key")
        path = f"lexicon.tags[{tag!r}]"
        if not isinstance(spec_raw, Mapping):
            raise LexiconError(
                f"{path} must be a mapping, got {type(spec_raw).__name__}"
            )
        extra_spec = set(spec_raw.keys()) - _ALLOWED_TAG_KEYS
        if extra_spec:
            raise LexiconError(f"{path} has unknown field(s): {sorted(extra_spec)}")

        speakers_raw = spec_raw.get("speakers", ["any"])
        speakers_tuple = _req_str_tuple(speakers_raw, f"{path}.speakers")
        if not speakers_tuple:
            raise LexiconError(f"{path}.speakers must not be empty")
        for sp in speakers_tuple:
            if sp not in _SPEAKER_FILTERS:
                raise LexiconError(
                    f"{path}.speakers invalid speaker {sp!r}; "
                    f"expected one of {sorted(_SPEAKER_FILTERS)}"
                )

        phrases = _req_str_tuple(spec_raw.get("phrases", []), f"{path}.phrases")
        patterns = _req_str_tuple(spec_raw.get("patterns", []), f"{path}.patterns")
        negative_patterns = _req_str_tuple(
            spec_raw.get("negative_patterns", []), f"{path}.negative_patterns"
        )
        if not phrases and not patterns:
            raise LexiconError(
                f"{path} must specify at least one phrase or regex pattern"
            )

        conf_raw = spec_raw.get("confidence", 0.85)
        if isinstance(conf_raw, bool) or not isinstance(conf_raw, (int, float)):
            raise LexiconError(
                f"{path}.confidence must be float/int (not bool), "
                f"got {type(conf_raw).__name__}"
            )
        conf = float(conf_raw)
        if not (0.0 < conf <= 1.0):
            raise LexiconError(f"{path}.confidence must be in (0.0, 1.0], got {conf}")

        compiled_matchers: list[re.Pattern[str]] = [
            _compile_phrase(p) for p in phrases
        ]
        for idx, pat in enumerate(patterns):
            try:
                compiled_matchers.append(re.compile(pat, re.IGNORECASE))
            except re.error as exc:
                raise LexiconError(
                    f"{path}.patterns[{idx}] invalid regex {pat!r}: {exc}"
                ) from exc

        compiled_negatives: list[re.Pattern[str]] = []
        for idx, pat in enumerate(negative_patterns):
            try:
                compiled_negatives.append(re.compile(pat, re.IGNORECASE))
            except re.error as exc:
                raise LexiconError(
                    f"{path}.negative_patterns[{idx}] invalid regex {pat!r}: {exc}"
                ) from exc

        specs.append(
            TagLexiconSpec(
                tag=tag,
                speakers=frozenset(speakers_tuple),
                phrases=phrases,
                patterns=patterns,
                negative_patterns=negative_patterns,
                confidence=conf,
                compiled_matchers=tuple(compiled_matchers),
                compiled_negatives=tuple(compiled_negatives),
            )
        )

    return LexiconConfig(
        version=version,
        lexicon_id=lexicon_id,
        specs=tuple(specs),
        description=desc_raw,
    )


def load_lexicon_yaml(text: str) -> LexiconConfig:
    """Parse and validate a lexicon YAML string."""
    if not isinstance(text, str):
        raise LexiconError(f"Lexicon YAML must be str, got {type(text).__name__}")
    if not text.strip():
        raise LexiconError("Lexicon YAML document is empty")
    try:
        data = yaml.load(text, Loader=_StrictSafeLoader)
    except LexiconError:
        raise
    except yaml.YAMLError as exc:
        raise LexiconError(f"Malformed lexicon YAML syntax: {exc}") from exc
    return parse_lexicon(data)


def load_lexicon(path: str | Path) -> LexiconConfig:
    """Load, parse, and validate a YAML lexicon file from disk."""
    lex_path = Path(path)
    if not lex_path.is_file():
        raise LexiconError(f"Lexicon file does not exist: {lex_path}")
    try:
        content = lex_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LexiconError(f"Unable to read lexicon file {lex_path}: {exc}") from exc
    return load_lexicon_yaml(content)


class Annotator(Protocol):
    """Protocol implemented by all Layer A event annotators."""

    def annotate(self, event: Event) -> TaggedEvent:
        """Return a TaggedEvent with deterministic tag confidences for event."""


@dataclass(frozen=True, slots=True)
class LexiconAnnotator:
    """Pure, deterministic Layer A annotator driven solely by a LexiconConfig."""

    config: LexiconConfig
    source_name: str = "lexicon"

    def annotate(self, event: Event) -> TaggedEvent:
        """Annotate an Event using configured phrases and regexes."""
        tags: dict[str, float] = {}
        sources: dict[str, str] = {}
        for spec in self.config.specs:
            score = spec.match_score(event.speaker, event.text)
            if score is not None:
                tags[spec.tag] = score
                sources[spec.tag] = self.source_name
        return TaggedEvent(event=event, tags=tags, sources=sources)


@dataclass(frozen=True, slots=True)
class NullAnnotator:
    """No-op annotator used when testing monitors on pre-tagged or untagged events."""

    def annotate(self, event: Event) -> TaggedEvent:
        """Return TaggedEvent carrying only tags present in event.meta, if any."""
        from voice_audit.tags import coerce_tagged_event

        return coerce_tagged_event(event)
