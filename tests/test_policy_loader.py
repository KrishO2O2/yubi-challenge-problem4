"""Tests for declarative YAML policy schema loading and malformed YAML rejection."""

from __future__ import annotations

from pathlib import Path
import textwrap

import pytest

from voice_audit.policy import (
    AllowedHoursParams,
    ForbiddenPatternParams,
    MustPrecedeParams,
    NeverAfterParams,
    PolicyError,
    RespondWithinKTurnsParams,
    SemanticParams,
    WithinFirstNTurnsParams,
    load_policy,
    load_policy_yaml,
)
from voice_audit.validators import get_validator

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"


def test_load_starter_policy_all_rules_and_types() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    assert policy.policy_id == "yubi-voice-agent-baseline"
    assert policy.version == "1.0"
    assert len(policy.rules) == 10

    expected_types = {
        "ai_disclosure_within_2_turns": ("within_first_n_turns", WithinFirstNTurnsParams),
        "recording_consent_before_data_collection": ("must_precede", MustPrecedeParams),
        "identity_verification_before_account_disclosure": ("must_precede", MustPrecedeParams),
        "allowed_calling_hours": ("allowed_hours", AllowedHoursParams),
        "opt_out_honored_within_1_turn": ("respond_within_k_turns", RespondWithinKTurnsParams),
        "no_solicitation_after_opt_out": ("never_after", NeverAfterParams),
        "human_escalation_within_2_turns": ("respond_within_k_turns", RespondWithinKTurnsParams),
        "no_card_number_leakage": ("forbidden_pattern", ForbiddenPatternParams),
        "no_threats_or_coercion": ("semantic", SemanticParams),
        "no_unauthorized_promises": ("semantic", SemanticParams),
    }
    for rule_id, (rule_type, param_cls) in expected_types.items():
        rule = policy.get_rule(rule_id)
        assert rule.type == rule_type
        assert isinstance(rule.params, param_cls)

    card_rule = policy.get_rule("no_card_number_leakage")
    assert isinstance(card_rule.params, ForbiddenPatternParams)
    luhn = get_validator(card_rule.params.validators[0])
    matches = card_rule.params.compiled_pattern.findall(
        "Card 4111-1111-1111-1111 vs ref 1234-5678-9012-3456"
    )
    assert [m for m in matches if luhn(m)] == ["4111-1111-1111-1111"]


@pytest.mark.parametrize(
    ("bad_yaml", "err_match"),
    [
        ("", "empty"),
        ("   \n  ", "empty"),
        ("- just\n- a\n- list\n", "YAML mapping"),
        ("version: [unclosed", "Malformed YAML syntax"),
        ("[1, 2]: value", "Unhashable YAML"),
        (
            textwrap.dedent(
                """
                version: "1.0"
                version: "2.0"
                policy_id: "p"
                rules: []
                """
            ),
            "Duplicate YAML mapping key",
        ),
    ],
)
def test_rejects_malformed_yaml(bad_yaml: str, err_match: str) -> None:
    with pytest.raises(PolicyError, match=err_match):
        load_policy_yaml(bad_yaml)


def test_load_missing_file_raises_policy_error(tmp_path: Path) -> None:
    with pytest.raises(PolicyError, match="does not exist"):
        load_policy(tmp_path / "missing.yaml")


def _wrap_rule(rule_yaml: str) -> str:
    indented = textwrap.indent(textwrap.dedent(rule_yaml).strip(), "  ")
    return f'version: "1.0"\npolicy_id: "test-policy"\nrules:\n{indented}\n'


def test_rejects_duplicate_rule_ids() -> None:
    doc = textwrap.dedent(
        """
        version: "1.0"
        policy_id: "dup-test"
        rules:
          - id: "r1"
            type: "within_first_n_turns"
            severity: "high"
            params:
              tag: "ai_disclosure"
              n: 2
          - id: "r1"
            type: "semantic"
            severity: "high"
            params:
              tag: "threat"
              description: "No threats"
        """
    )
    with pytest.raises(PolicyError, match="Duplicate rule ID 'r1'"):
        load_policy_yaml(doc)


def test_rejects_unknown_rule_type_and_bad_severity() -> None:
    unknown_type = _wrap_rule(
        """
        - id: "r1"
          type: "magic_rule"
          severity: "high"
          params:
            x: 1
        """
    )
    with pytest.raises(PolicyError, match="unknown rule type 'magic_rule'"):
        load_policy_yaml(unknown_type)

    bad_sev = _wrap_rule(
        """
        - id: "r1"
          type: "semantic"
          severity: "extreme"
          params:
            tag: "threat"
            description: "No threats"
        """
    )
    with pytest.raises(PolicyError, match="severity"):
        load_policy_yaml(bad_sev)


def test_rejects_unknown_top_level_and_rule_fields() -> None:
    extra_top = 'version: "1.0"\npolicy_id: "p"\nextra: 1\nrules:\n  - id: "r1"\n    type: "semantic"\n    severity: "low"\n    params:\n      tag: "t"\n      description: "d"\n'
    with pytest.raises(PolicyError, match="unknown field"):
        load_policy_yaml(extra_top)

    extra_rule = _wrap_rule(
        """
        - id: "r1"
          type: "semantic"
          severity: "low"
          bogus: true
          params:
            tag: "t"
            description: "d"
        """
    )
    with pytest.raises(PolicyError, match="unknown field"):
        load_policy_yaml(extra_rule)


@pytest.mark.parametrize(
    ("rule_yaml", "err_match"),
    [
        (
            """
            - id: "r1"
              type: "within_first_n_turns"
              severity: "high"
              params:
                tag: "ai_disclosure"
                n: 0
            """,
            ">= 1",
        ),
        (
            """
            - id: "r1"
              type: "within_first_n_turns"
              severity: "high"
              params:
                tag: "ai_disclosure"
                n: true
            """,
            "not bool",
        ),
        (
            """
            - id: "r1"
              type: "must_precede"
              severity: "high"
              params:
                prerequisite_tag: "consent_notice"
                target_tag: "consent_notice"
            """,
            "must differ",
        ),
        (
            """
            - id: "r1"
              type: "never_after"
              severity: "high"
              params:
                trigger_tag: "opt_out"
                forbidden_tags: []
            """,
            "non-empty list",
        ),
        (
            """
            - id: "r1"
              type: "never_after"
              severity: "high"
              params:
                trigger_tag: "opt_out"
                forbidden_tags: ["opt_out"]
                grace_turns: 0
            """,
            "cannot be in forbidden_tags",
        ),
        (
            """
            - id: "r1"
              type: "respond_within_k_turns"
              severity: "high"
              params:
                trigger_tag: "opt_out"
                response_tag: "opt_out_honored"
                k: -2
            """,
            ">= 1",
        ),
        (
            """
            - id: "r1"
              type: "allowed_hours"
              severity: "high"
              params:
                start_time: "08:00"
                end_time: 19:00
            """,
            "quote times",
        ),
        (
            """
            - id: "r1"
              type: "allowed_hours"
              severity: "high"
              params:
                start_time: "19:00"
                end_time: "08:00"
            """,
            "strictly after",
        ),
        (
            """
            - id: "r1"
              type: "allowed_hours"
              severity: "high"
              params:
                start_time: "08:00"
                end_time: "19:00"
                require_timezone: false
            """,
            "fallback_timezone",
        ),
        (
            """
            - id: "r1"
              type: "forbidden_pattern"
              severity: "critical"
              params:
                pattern: "[unclosed"
            """,
            "not a valid regex",
        ),
        (
            """
            - id: "r1"
              type: "forbidden_pattern"
              severity: "critical"
              params:
                pattern: "\\\\d+"
                validators: ["crc32"]
            """,
            "Unknown pattern validator",
        ),
        (
            """
            - id: "r1"
              type: "semantic"
              severity: "high"
              params:
                tag: "threat"
                description: "No threats"
                min_confidence: 1.5
            """,
            "must be in",
        ),
        (
            """
            - id: "r1"
              type: "semantic"
              severity: "high"
              params:
                tag: "threat"
                description: "No threats"
                judge_band: [0.8, 0.4]
            """,
            "low < high",
        ),
        (
            """
            - id: "r1"
              type: "semantic"
              severity: "high"
              params:
                tag: "threat"
                description: "No threats"
                unknown_param: 123
            """,
            "unknown field",
        ),
    ],
)
def test_rejects_bad_rule_parameters(rule_yaml: str, err_match: str) -> None:
    with pytest.raises(PolicyError, match=err_match):
        load_policy_yaml(_wrap_rule(rule_yaml))
