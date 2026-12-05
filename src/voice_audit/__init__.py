"""AI Voice Agent Safety & Invariant Verification package.

Invariant: All exported domain contracts and policy loaders validate inputs strictly at
boundaries and operate deterministically without wall-clock or network dependencies.
"""

from __future__ import annotations

from voice_audit.models import (
    VALID_RULE_TYPES,
    VALID_SEVERITIES,
    VALID_SPEAKERS,
    Event,
    EvidenceSpan,
    Violation,
    compute_violation_id,
)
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
    load_policy,
    load_policy_yaml,
    parse_policy,
)
from voice_audit.validators import VALIDATOR_REGISTRY, get_validator, luhn_check

__all__ = [
    "AllowedHoursParams",
    "Event",
    "EvidenceSpan",
    "ForbiddenPatternParams",
    "MustPrecedeParams",
    "NeverAfterParams",
    "Policy",
    "PolicyError",
    "RespondWithinKTurnsParams",
    "Rule",
    "SemanticParams",
    "VALIDATOR_REGISTRY",
    "VALID_RULE_TYPES",
    "VALID_SEVERITIES",
    "VALID_SPEAKERS",
    "Violation",
    "WithinFirstNTurnsParams",
    "compute_violation_id",
    "get_validator",
    "load_policy",
    "load_policy_yaml",
    "luhn_check",
    "parse_policy",
]
