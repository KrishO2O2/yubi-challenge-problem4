"""Declarative policy schema and strict YAML loader for voice-agent auditing.

Invariant: Every parsed Policy guarantees unique rule IDs, duplicate-key-free YAML
mappings, recognized rule types and severities, pre-compiled regex patterns, verified
validator references, and strictly validated per-rule-type parameters.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from voice_audit.models import VALID_RULE_TYPES, VALID_SEVERITIES, VALID_SPEAKERS
from voice_audit.validators import get_validator

_RULE_SPEAKER_FILTERS: frozenset[str] = VALID_SPEAKERS | frozenset({"any"})
_ALLOWED_POLICY_KEYS: frozenset[str] = frozenset(
    {"version", "policy_id", "description", "rules"}
)
_REQUIRED_POLICY_KEYS: frozenset[str] = frozenset({"version", "policy_id", "rules"})
_ALLOWED_RULE_KEYS: frozenset[str] = frozenset(
    {"id", "type", "severity", "description", "enabled", "params"}
)
_REQUIRED_RULE_KEYS: frozenset[str] = frozenset({"id", "type", "severity", "params"})
_HHMM_RE = re.compile(r"^(\d{2}):(\d{2})$")


class PolicyError(ValueError):
    """Raised when a policy YAML file or rule definition fails schema validation."""


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader subclass that rejects duplicate keys in any mapping."""


def _construct_mapping_strict(
    loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, Hashable):
            raise PolicyError(
                f"Unhashable YAML mapping key at line {key_node.start_mark.line + 1}"
            )
        if key in mapping:
            raise PolicyError(
                f"Duplicate YAML mapping key {key!r} at line {key_node.start_mark.line + 1}"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_strict,
)


def _req_non_empty_str(val: object, path: str) -> str:
    if not isinstance(val, str):
        raise PolicyError(f"{path} must be a str, got {type(val).__name__}")
    if not val.strip():
        raise PolicyError(f"{path} must be a non-empty str")
    return val


def _req_str(val: object, path: str) -> str:
    if not isinstance(val, str):
        raise PolicyError(f"{path} must be a str, got {type(val).__name__}")
    return val


def _req_bool(val: object, path: str) -> bool:
    if not isinstance(val, bool):
        raise PolicyError(f"{path} must be a bool, got {type(val).__name__}")
    return val


def _req_int(val: object, path: str, *, min_value: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PolicyError(f"{path} must be an int (not bool), got {type(val).__name__}")
    if val < min_value:
        raise PolicyError(f"{path} must be >= {min_value}, got {val}")
    return val


def _req_float(
    val: object, path: str, *, min_val: float, max_val: float, inclusive_min: bool = True
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PolicyError(
            f"{path} must be a float or int (not bool), got {type(val).__name__}"
        )
    f = float(val)
    if not math.isfinite(f):
        raise PolicyError(f"{path} must be finite, got {val!r}")
    too_small = f < min_val if inclusive_min else f <= min_val
    if too_small or f > max_val:
        bracket = "[" if inclusive_min else "("
        raise PolicyError(f"{path} must be in {bracket}{min_val}, {max_val}], got {f}")
    return f


def _req_speaker(val: object, path: str) -> str:
    s = _req_non_empty_str(val, path)
    if s not in _RULE_SPEAKER_FILTERS:
        allowed = ", ".join(sorted(_RULE_SPEAKER_FILTERS))
        raise PolicyError(f"{path} must be one of [{allowed}], got {s!r}")
    return s


def _req_str_list(
    val: object, path: str, *, allow_empty: bool = False, unique: bool = True
) -> tuple[str, ...]:
    if not isinstance(val, list):
        raise PolicyError(f"{path} must be a list of strings, got {type(val).__name__}")
    if not allow_empty and len(val) == 0:
        raise PolicyError(f"{path} must be a non-empty list")
    items: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(val):
        s = _req_non_empty_str(item, f"{path}[{idx}]")
        if unique and s in seen:
            raise PolicyError(f"{path} contains duplicate entry {s!r}")
        seen.add(s)
        items.append(s)
    return tuple(items)


def _check_keys(
    mapping: Mapping[str, Any],
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    path: str,
) -> None:
    for key in mapping:
        if not isinstance(key, str):
            raise PolicyError(f"{path} keys must be strings, got {key!r}")
    missing = required - mapping.keys()
    if missing:
        raise PolicyError(f"{path} missing required field(s): {sorted(missing)}")
    extra = set(mapping.keys()) - allowed
    if extra:
        raise PolicyError(f"{path} has unknown field(s): {sorted(extra)}")


def _parse_hhmm(val: object, path: str, *, allow_2400: bool) -> tuple[str, int]:
    if not isinstance(val, str):
        hint = (
            " (quote times like \"19:00\" in YAML)"
            if isinstance(val, int)
            else ""
        )
        raise PolicyError(
            f"{path} must be an 'HH:MM' string{hint}, got {type(val).__name__} ({val!r})"
        )
    match = _HHMM_RE.match(val)
    if not match:
        raise PolicyError(f"{path} must match 'HH:MM', got {val!r}")
    hh = int(match.group(1))
    mm = int(match.group(2))
    if hh == 24 and mm == 0 and allow_2400:
        return val, 24 * 60
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise PolicyError(f"{path} has invalid time {val!r}")
    return val, hh * 60 + mm


@dataclass(frozen=True, slots=True)
class WithinFirstNTurnsParams:
    """Parameters for within_first_n_turns rules."""

    tag: str
    n: int
    speaker: str = "agent"
    require_if_fewer_turns: bool = True


@dataclass(frozen=True, slots=True)
class MustPrecedeParams:
    """Parameters for must_precede rules."""

    prerequisite_tag: str
    target_tag: str
    allow_same_turn: bool = False
    require_prerequisite_always: bool = False
    meta_satisfied_flag: str | None = None


@dataclass(frozen=True, slots=True)
class NeverAfterParams:
    """Parameters for never_after rules."""

    trigger_tag: str
    forbidden_tags: tuple[str, ...]
    grace_turns: int = 0
    speaker: str = "any"


@dataclass(frozen=True, slots=True)
class RespondWithinKTurnsParams:
    """Parameters for respond_within_k_turns rules."""

    trigger_tag: str
    response_tag: str
    k: int
    trigger_speaker: str = "customer"
    response_speaker: str = "agent"
    fail_if_call_ends: bool = True


@dataclass(frozen=True, slots=True)
class AllowedHoursParams:
    """Parameters for allowed_hours rules."""

    start_time: str
    end_time: str
    start_minutes: int
    end_minutes: int
    timezone_meta_key: str = "customer_timezone"
    require_timezone: bool = True
    fallback_timezone: str | None = None


@dataclass(frozen=True, slots=True)
class ForbiddenPatternParams:
    """Parameters for forbidden_pattern rules."""

    pattern: str
    compiled_pattern: re.Pattern[str]
    validators: tuple[str, ...] = ()
    speaker: str = "any"
    case_sensitive: bool = True
    redact_in_evidence: bool = True


@dataclass(frozen=True, slots=True)
class SemanticParams:
    """Parameters for semantic rules."""

    tag: str
    description: str
    speaker: str = "agent"
    min_confidence: float = 0.7
    judge_band: tuple[float, float] | None = None
    examples: tuple[str, ...] = ()


RuleParams = Union[
    WithinFirstNTurnsParams,
    MustPrecedeParams,
    NeverAfterParams,
    RespondWithinKTurnsParams,
    AllowedHoursParams,
    ForbiddenPatternParams,
    SemanticParams,
]


def _parse_within_first_n_turns(raw: Mapping[str, Any], path: str) -> WithinFirstNTurnsParams:
    _check_keys(
        raw,
        required=frozenset({"tag", "n"}),
        allowed=frozenset({"tag", "n", "speaker", "require_if_fewer_turns"}),
        path=path,
    )
    return WithinFirstNTurnsParams(
        tag=_req_non_empty_str(raw["tag"], f"{path}.tag"),
        n=_req_int(raw["n"], f"{path}.n", min_value=1),
        speaker=_req_speaker(raw.get("speaker", "agent"), f"{path}.speaker"),
        require_if_fewer_turns=_req_bool(
            raw.get("require_if_fewer_turns", True),
            f"{path}.require_if_fewer_turns",
        ),
    )


def _parse_must_precede(raw: Mapping[str, Any], path: str) -> MustPrecedeParams:
    _check_keys(
        raw,
        required=frozenset({"prerequisite_tag", "target_tag"}),
        allowed=frozenset(
            {
                "prerequisite_tag",
                "target_tag",
                "allow_same_turn",
                "require_prerequisite_always",
                "meta_satisfied_flag",
            }
        ),
        path=path,
    )
    prereq = _req_non_empty_str(raw["prerequisite_tag"], f"{path}.prerequisite_tag")
    target = _req_non_empty_str(raw["target_tag"], f"{path}.target_tag")
    if prereq == target:
        raise PolicyError(
            f"{path}: prerequisite_tag and target_tag must differ (got {prereq!r})"
        )
    meta_flag_raw = raw.get("meta_satisfied_flag")
    meta_flag: str | None = None
    if meta_flag_raw is not None:
        meta_flag = _req_non_empty_str(meta_flag_raw, f"{path}.meta_satisfied_flag")
    return MustPrecedeParams(
        prerequisite_tag=prereq,
        target_tag=target,
        allow_same_turn=_req_bool(
            raw.get("allow_same_turn", False), f"{path}.allow_same_turn"
        ),
        require_prerequisite_always=_req_bool(
            raw.get("require_prerequisite_always", False),
            f"{path}.require_prerequisite_always",
        ),
        meta_satisfied_flag=meta_flag,
    )


def _parse_never_after(raw: Mapping[str, Any], path: str) -> NeverAfterParams:
    _check_keys(
        raw,
        required=frozenset({"trigger_tag", "forbidden_tags"}),
        allowed=frozenset({"trigger_tag", "forbidden_tags", "grace_turns", "speaker"}),
        path=path,
    )
    trigger = _req_non_empty_str(raw["trigger_tag"], f"{path}.trigger_tag")
    forbidden = _req_str_list(
        raw["forbidden_tags"], f"{path}.forbidden_tags", allow_empty=False, unique=True
    )
    grace = _req_int(raw.get("grace_turns", 0), f"{path}.grace_turns", min_value=0)
    if grace == 0 and trigger in forbidden:
        raise PolicyError(
            f"{path}: trigger_tag {trigger!r} cannot be in forbidden_tags when grace_turns == 0"
        )
    speaker = _req_speaker(raw.get("speaker", "any"), f"{path}.speaker")
    return NeverAfterParams(
        trigger_tag=trigger,
        forbidden_tags=forbidden,
        grace_turns=grace,
        speaker=speaker,
    )


def _parse_respond_within_k_turns(
    raw: Mapping[str, Any], path: str
) -> RespondWithinKTurnsParams:
    _check_keys(
        raw,
        required=frozenset({"trigger_tag", "response_tag", "k"}),
        allowed=frozenset(
            {
                "trigger_tag",
                "response_tag",
                "k",
                "trigger_speaker",
                "response_speaker",
                "fail_if_call_ends",
            }
        ),
        path=path,
    )
    trigger = _req_non_empty_str(raw["trigger_tag"], f"{path}.trigger_tag")
    response = _req_non_empty_str(raw["response_tag"], f"{path}.response_tag")
    if trigger == response:
        raise PolicyError(
            f"{path}: trigger_tag and response_tag must differ (got {trigger!r})"
        )
    return RespondWithinKTurnsParams(
        trigger_tag=trigger,
        response_tag=response,
        k=_req_int(raw["k"], f"{path}.k", min_value=1),
        trigger_speaker=_req_speaker(
            raw.get("trigger_speaker", "customer"), f"{path}.trigger_speaker"
        ),
        response_speaker=_req_speaker(
            raw.get("response_speaker", "agent"), f"{path}.response_speaker"
        ),
        fail_if_call_ends=_req_bool(
            raw.get("fail_if_call_ends", True), f"{path}.fail_if_call_ends"
        ),
    )


def _parse_allowed_hours(raw: Mapping[str, Any], path: str) -> AllowedHoursParams:
    _check_keys(
        raw,
        required=frozenset({"start_time", "end_time"}),
        allowed=frozenset(
            {
                "start_time",
                "end_time",
                "timezone_meta_key",
                "require_timezone",
                "fallback_timezone",
            }
        ),
        path=path,
    )
    start_str, start_min = _parse_hhmm(
        raw["start_time"], f"{path}.start_time", allow_2400=False
    )
    end_str, end_min = _parse_hhmm(
        raw["end_time"], f"{path}.end_time", allow_2400=True
    )
    if end_min <= start_min:
        raise PolicyError(
            f"{path}: end_time ({end_str!r}) must be strictly after start_time ({start_str!r})"
        )
    tz_key = _req_non_empty_str(
        raw.get("timezone_meta_key", "customer_timezone"), f"{path}.timezone_meta_key"
    )
    require_tz = _req_bool(
        raw.get("require_timezone", True), f"{path}.require_timezone"
    )
    fallback_raw = raw.get("fallback_timezone")
    fallback_tz: str | None = None
    if fallback_raw is not None:
        fallback_tz = _req_non_empty_str(fallback_raw, f"{path}.fallback_timezone")
        try:
            ZoneInfo(fallback_tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise PolicyError(
                f"{path}.fallback_timezone is not a valid IANA timezone: {fallback_tz!r}"
            ) from exc
    if not require_tz and fallback_tz is None:
        raise PolicyError(
            f"{path}: fallback_timezone must be set when require_timezone is false"
        )
    return AllowedHoursParams(
        start_time=start_str,
        end_time=end_str,
        start_minutes=start_min,
        end_minutes=end_min,
        timezone_meta_key=tz_key,
        require_timezone=require_tz,
        fallback_timezone=fallback_tz,
    )


def _parse_forbidden_pattern(raw: Mapping[str, Any], path: str) -> ForbiddenPatternParams:
    _check_keys(
        raw,
        required=frozenset({"pattern"}),
        allowed=frozenset(
            {
                "pattern",
                "validators",
                "speaker",
                "case_sensitive",
                "redact_in_evidence",
            }
        ),
        path=path,
    )
    pattern = _req_non_empty_str(raw["pattern"], f"{path}.pattern")
    case_sensitive = _req_bool(
        raw.get("case_sensitive", True), f"{path}.case_sensitive"
    )
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise PolicyError(f"{path}.pattern is not a valid regex: {exc}") from exc

    validators_raw = raw.get("validators", [])
    validators = _req_str_list(
        validators_raw, f"{path}.validators", allow_empty=True, unique=True
    )
    for v_name in validators:
        try:
            get_validator(v_name)
        except ValueError as exc:
            raise PolicyError(f"{path}.validators: {exc}") from exc

    return ForbiddenPatternParams(
        pattern=pattern,
        compiled_pattern=compiled,
        validators=validators,
        speaker=_req_speaker(raw.get("speaker", "any"), f"{path}.speaker"),
        case_sensitive=case_sensitive,
        redact_in_evidence=_req_bool(
            raw.get("redact_in_evidence", True), f"{path}.redact_in_evidence"
        ),
    )


def _parse_semantic(raw: Mapping[str, Any], path: str) -> SemanticParams:
    _check_keys(
        raw,
        required=frozenset({"tag", "description"}),
        allowed=frozenset(
            {"tag", "description", "speaker", "min_confidence", "judge_band", "examples"}
        ),
        path=path,
    )
    tag = _req_non_empty_str(raw["tag"], f"{path}.tag")
    desc = _req_non_empty_str(raw["description"], f"{path}.description")
    speaker = _req_speaker(raw.get("speaker", "agent"), f"{path}.speaker")
    min_conf = _req_float(
        raw.get("min_confidence", 0.7),
        f"{path}.min_confidence",
        min_val=0.0,
        max_val=1.0,
        inclusive_min=False,
    )

    judge_band_raw = raw.get("judge_band")
    judge_band: tuple[float, float] | None = None
    if judge_band_raw is not None:
        if not isinstance(judge_band_raw, (list, tuple)) or len(judge_band_raw) != 2:
            raise PolicyError(
                f"{path}.judge_band must be a 2-element list [low, high]"
            )
        low = _req_float(
            judge_band_raw[0],
            f"{path}.judge_band[0]",
            min_val=0.0,
            max_val=1.0,
            inclusive_min=True,
        )
        high = _req_float(
            judge_band_raw[1],
            f"{path}.judge_band[1]",
            min_val=0.0,
            max_val=1.0,
            inclusive_min=True,
        )
        if not (low < high):
            raise PolicyError(
                f"{path}.judge_band must satisfy low < high, got [{low}, {high}]"
            )
        judge_band = (low, high)

    examples = _req_str_list(
        raw.get("examples", []), f"{path}.examples", allow_empty=True, unique=True
    )
    return SemanticParams(
        tag=tag,
        description=desc,
        speaker=speaker,
        min_confidence=min_conf,
        judge_band=judge_band,
        examples=examples,
    )


_PARAM_PARSERS: dict[str, Any] = {
    "within_first_n_turns": _parse_within_first_n_turns,
    "must_precede": _parse_must_precede,
    "never_after": _parse_never_after,
    "respond_within_k_turns": _parse_respond_within_k_turns,
    "allowed_hours": _parse_allowed_hours,
    "forbidden_pattern": _parse_forbidden_pattern,
    "semantic": _parse_semantic,
}


@dataclass(frozen=True, slots=True)
class Rule:
    """Validated declarative policy rule compiled into typed parameters."""

    id: str
    type: str
    severity: str
    params: RuleParams
    description: str = ""
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class Policy:
    """Immutable, strictly validated policy specification containing unique rules."""

    version: str
    policy_id: str
    rules: tuple[Rule, ...]
    description: str = ""
    rules_by_id: Mapping[str, Rule] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "rules_by_id", MappingProxyType({r.id: r for r in self.rules})
        )

    def get_rule(self, rule_id: str) -> Rule:
        """Retrieve a rule by ID or raise KeyError."""
        return self.rules_by_id[rule_id]


def parse_policy(raw_data: object) -> Policy:
    """Validate an already-parsed YAML mapping into a Policy instance."""
    if not isinstance(raw_data, Mapping):
        raise PolicyError(
            f"Policy root must be a YAML mapping, got {type(raw_data).__name__}"
        )
    _check_keys(
        raw_data,
        required=_REQUIRED_POLICY_KEYS,
        allowed=_ALLOWED_POLICY_KEYS,
        path="policy",
    )

    version = _req_non_empty_str(raw_data["version"], "policy.version")
    policy_id = _req_non_empty_str(raw_data["policy_id"], "policy.policy_id")
    description = _req_str(raw_data.get("description", ""), "policy.description")

    rules_raw = raw_data["rules"]
    if not isinstance(rules_raw, list) or len(rules_raw) == 0:
        raise PolicyError("policy.rules must be a non-empty list of rule mappings")

    parsed_rules: list[Rule] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(rules_raw):
        rule_path = f"policy.rules[{idx}]"
        if not isinstance(item, Mapping):
            raise PolicyError(
                f"{rule_path} must be a mapping, got {type(item).__name__}"
            )
        _check_keys(
            item,
            required=_REQUIRED_RULE_KEYS,
            allowed=_ALLOWED_RULE_KEYS,
            path=rule_path,
        )

        rule_id = _req_non_empty_str(item["id"], f"{rule_path}.id")
        if rule_id in seen_ids:
            raise PolicyError(f"Duplicate rule ID {rule_id!r} at {rule_path}")
        seen_ids.add(rule_id)

        rule_type = _req_non_empty_str(item["type"], f"{rule_path}.type")
        if rule_type not in VALID_RULE_TYPES:
            allowed_types = ", ".join(sorted(VALID_RULE_TYPES))
            raise PolicyError(
                f"{rule_path}.type ({rule_id!r}): unknown rule type {rule_type!r}; "
                f"valid types: [{allowed_types}]"
            )

        severity = _req_non_empty_str(item["severity"], f"{rule_path}.severity")
        if severity not in VALID_SEVERITIES:
            allowed_sev = ", ".join(sorted(VALID_SEVERITIES))
            raise PolicyError(
                f"{rule_path}.severity ({rule_id!r}): must be one of [{allowed_sev}], "
                f"got {severity!r}"
            )

        rule_desc = _req_str(item.get("description", ""), f"{rule_path}.description")
        enabled = _req_bool(item.get("enabled", True), f"{rule_path}.enabled")

        raw_params = item["params"]
        if not isinstance(raw_params, Mapping):
            raise PolicyError(
                f"{rule_path}.params ({rule_id!r}) must be a mapping, "
                f"got {type(raw_params).__name__}"
            )

        parser = _PARAM_PARSERS[rule_type]
        typed_params = parser(raw_params, f"{rule_path}({rule_id}).params")

        parsed_rules.append(
            Rule(
                id=rule_id,
                type=rule_type,
                severity=severity,
                params=typed_params,
                description=rule_desc,
                enabled=enabled,
            )
        )

    return Policy(
        version=version,
        policy_id=policy_id,
        rules=tuple(parsed_rules),
        description=description,
    )


def load_policy_yaml(text: str) -> Policy:
    """Parse and validate a YAML policy document string."""
    if not isinstance(text, str):
        raise PolicyError(f"Policy YAML input must be a str, got {type(text).__name__}")
    if not text.strip():
        raise PolicyError("Policy YAML document is empty")
    try:
        data = yaml.load(text, Loader=_StrictSafeLoader)
    except PolicyError:
        raise
    except yaml.YAMLError as exc:
        raise PolicyError(f"Malformed YAML syntax: {exc}") from exc
    return parse_policy(data)


def load_policy(path: str | Path) -> Policy:
    """Load, parse, and strictly validate a YAML policy file from disk."""
    policy_path = Path(path)
    if not policy_path.is_file():
        raise PolicyError(f"Policy file does not exist: {policy_path}")
    try:
        content = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"Unable to read policy file {policy_path}: {exc}") from exc
    return load_policy_yaml(content)
