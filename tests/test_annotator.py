"""Tests for YAML-driven LexiconConfig validation and LexiconAnnotator."""

from __future__ import annotations

from pathlib import Path
import textwrap

import pytest

from voice_audit.annotator import (
    LexiconAnnotator,
    LexiconError,
    load_lexicon,
    load_lexicon_yaml,
)
from voice_audit.models import Event

DEFAULT_LEXICON_PATH = (
    Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"
)


def _ev(speaker: str, text: str, seq: int = 0) -> Event:
    return Event(
        call_id="c1",
        seq=seq,
        ts=1733385600.0,
        speaker=speaker,
        text=text,
        meta={"agent_id": "a1", "customer_timezone": "Asia/Kolkata"},
    )


def test_default_lexicon_annotates_expected_tags_and_respects_speakers() -> None:
    annotator = LexiconAnnotator(config=load_lexicon(DEFAULT_LEXICON_PATH))

    t1 = annotator.annotate(
        _ev("agent", "Hello, I am an AI assistant and this call may be recorded for quality.")
    )
    assert t1.has_tag("ai_disclosure")
    assert t1.has_tag("consent_notice")

    # Speaker filter: customer saying "ai assistant" does not emit agent-only ai_disclosure.
    t2 = annotator.annotate(_ev("customer", "Are you an AI assistant? Please opt out."))
    assert not t2.has_tag("ai_disclosure")
    assert t2.has_tag("opt_out")

    # Word boundary: "opt out" should not match inside "adopt outside".
    t3 = annotator.annotate(_ev("customer", "I will adopt outside options."))
    assert not t3.has_tag("opt_out")


def test_negative_patterns_suppress_false_positives() -> None:
    cfg = load_lexicon_yaml(
        textwrap.dedent(
            """
            version: "1.0"
            lexicon_id: "neg-test"
            tags:
              threat:
                speakers: ["agent"]
                confidence: 0.9
                phrases: ["arrest"]
                negative_patterns: ['\\bnot\\s+(?:going\\s+to\\s+)?arrest\\b']
            """
        )
    )
    annotator = LexiconAnnotator(config=cfg)
    assert not annotator.annotate(_ev("agent", "We are not going to arrest anyone.")).has_tag("threat")
    assert annotator.annotate(_ev("agent", "Police will arrest you today.")).has_tag("threat")


@pytest.mark.parametrize(
    ("bad_yaml", "err_match"),
    [
        ("", "empty"),
        ("version: [unclosed", "Malformed lexicon YAML"),
        (
            'version: "1.0"\nversion: "2.0"\nlexicon_id: "l"\ntags: {}',
            "Duplicate YAML mapping key",
        ),
        (
            'version: "1.0"\nlexicon_id: "l"\ntags:\n  t:\n    phrases: []\n',
            "at least one phrase or regex",
        ),
        (
            'version: "1.0"\nlexicon_id: "l"\ntags:\n  t:\n    speakers: ["alien"]\n    phrases: ["hi"]\n',
            "invalid speaker",
        ),
        (
            'version: "1.0"\nlexicon_id: "l"\ntags:\n  t:\n    patterns: ["[bad"]\n',
            "invalid regex",
        ),
        (
            'version: "1.0"\nlexicon_id: "l"\ntags:\n  t:\n    phrases: ["hi"]\n    confidence: 1.5\n',
            "confidence",
        ),
    ],
)
def test_rejects_malformed_lexicon_yaml(bad_yaml: str, err_match: str) -> None:
    with pytest.raises(LexiconError, match=err_match):
        load_lexicon_yaml(bad_yaml)
