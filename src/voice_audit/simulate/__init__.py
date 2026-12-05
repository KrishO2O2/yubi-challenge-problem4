"""Deterministic synthetic call simulation package for testing and evaluation.

Invariant: Template families are disjoint across train/dev/test splits and generation
uses only explicit seeded PRNGs with zero wall-clock or lexicon-config coupling.
"""

from __future__ import annotations

from voice_audit.simulate.families import (
    DEV_POOLS,
    POOLS_BY_SPLIT,
    TEST_POOLS,
    TRAIN_POOLS,
    SplitName,
    SplitPools,
)
from voice_audit.simulate.generator import (
    DEFAULT_RULE_IDS,
    GeneratorConfig,
    GroundTruthLabel,
    SimulatedCall,
    SimulatedDataset,
    generate_call,
    generate_dataset,
    make_luhn_pan,
    make_non_luhn_ref,
    obfuscate_text,
)

__all__ = [
    "DEFAULT_RULE_IDS",
    "DEV_POOLS",
    "GeneratorConfig",
    "GroundTruthLabel",
    "POOLS_BY_SPLIT",
    "SimulatedCall",
    "SimulatedDataset",
    "SplitName",
    "SplitPools",
    "TEST_POOLS",
    "TRAIN_POOLS",
    "generate_call",
    "generate_dataset",
    "make_luhn_pan",
    "make_non_luhn_ref",
    "obfuscate_text",
]
