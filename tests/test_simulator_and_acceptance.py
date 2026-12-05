"""Simulator isolation tests and Step 3 acceptance precision/recall measurements."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from voice_audit.annotator import Annotator, LexiconAnnotator, load_lexicon
from voice_audit.engine import audit_events
from voice_audit.models import Event
from voice_audit.policy import load_policy
from voice_audit.simulate import (
    DEFAULT_RULE_IDS,
    DEV_POOLS,
    TEST_POOLS,
    TRAIN_POOLS,
    GeneratorConfig,
    SplitPools,
    generate_dataset,
)
from voice_audit.tags import TaggedEvent

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_lexicon.yaml"


class _GroundTruthAnnotator:
    """Test-only adapter feeding simulator ground-truth TaggedEvents into AuditEngine."""

    def __init__(self, tagged_events: list[TaggedEvent]) -> None:
        self._by_key: Mapping[tuple[str, int], TaggedEvent] = {
            (tev.event.call_id, tev.event.seq): tev for tev in tagged_events
        }

    def annotate(self, event: Event) -> TaggedEvent:
        return self._by_key[(event.call_id, event.seq)]


def _pool_phrases(pool: SplitPools) -> set[str]:
    attrs = (
        "ai_disclosure",
        "consent_notice",
        "data_collection",
        "identity_verification",
        "account_disclosure",
        "opt_out",
        "opt_out_honored",
        "escalation_request",
        "escalation_handoff",
        "sales_pitch",
        "payment_request",
        "threat",
        "unauthorized_promise",
        "neutral_agent",
        "neutral_customer",
    )
    phrases: set[str] = set()
    for attr in attrs:
        phrases.update(getattr(pool, attr))
    for cust, agent in pool.hard_negatives_customer:
        phrases.add(cust)
        phrases.add(agent)
    return phrases


def _precision_recall(
    predicted: set[tuple[str, str]], ground_truth: set[tuple[str, str]]
) -> tuple[float, float]:
    tp = len(predicted & ground_truth)
    precision = tp / len(predicted) if predicted else (1.0 if not ground_truth else 0.0)
    recall = tp / len(ground_truth) if ground_truth else 1.0
    return precision, recall


def test_train_dev_test_template_families_are_strictly_disjoint() -> None:
    tr = _pool_phrases(TRAIN_POOLS)
    dv = _pool_phrases(DEV_POOLS)
    te = _pool_phrases(TEST_POOLS)
    assert tr.isdisjoint(dv)
    assert tr.isdisjoint(te)
    assert dv.isdisjoint(te)


def test_generator_determinism_and_base_rate_configuration() -> None:
    cfg = GeneratorConfig(default_violation_rate=0.015)
    ds1 = generate_dataset("train", 100, seed=123, config=cfg)
    ds2 = generate_dataset("train", 100, seed=123, config=cfg)
    ds3 = generate_dataset("train", 100, seed=456, config=cfg)
    assert ds1 == ds2
    assert ds1 != ds3

    # With 1000 calls at default 1.5% per rule, violations stay in realistic low-base-rate range.
    ds_base = generate_dataset("dev", 1000, seed=7, config=cfg)
    injected_per_rule = {
        rid: sum(1 for c in ds_base.calls for lbl in c.labels if lbl.rule_id == rid)
        for rid in DEFAULT_RULE_IDS
    }
    for rid, count in injected_per_rule.items():
        assert 3 <= count <= 40, f"Unexpected count {count} for rule {rid} at 1.5% base rate"


def test_acceptance_monitors_with_ground_truth_reach_exact_1_0_and_lexicon_measured_on_test() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    lexicon = LexiconAnnotator(load_lexicon(DEFAULT_LEXICON_PATH))

    # Exercise all 10 rules thoroughly across splits (5% rate over 300 calls per split)
    eval_cfg = GeneratorConfig(default_violation_rate=0.05)
    for split in ("train", "dev", "test"):
        ds = generate_dataset(split, 300, seed=2026, config=eval_cfg)  # type: ignore[arg-type]
        gt_pairs = ds.ground_truth_pairs()
        assert len(gt_pairs) >= 100
        # Confirm every rule was injected at least once in each split.
        assert {rid for _, rid in gt_pairs} == set(DEFAULT_RULE_IDS)

        gt_annotator: Annotator = _GroundTruthAnnotator(ds.all_tagged_events())
        v_gt, _ = audit_events(ds.all_events(), policy, gt_annotator, num_shards=1)
        pred_gt = {(v.call_id, v.rule_id) for v in v_gt}
        prec_gt, rec_gt = _precision_recall(pred_gt, gt_pairs)
        assert prec_gt == 1.0, f"Ground-truth precision != 1.0 on {split}: {prec_gt}"
        assert rec_gt == 1.0, f"Ground-truth recall != 1.0 on {split}: {rec_gt}"

        if split == "test":
            v_lex, _ = audit_events(ds.all_events(), policy, lexicon, num_shards=1)
            pred_lex = {(v.call_id, v.rule_id) for v in v_lex}
            prec_lex, rec_lex = _precision_recall(pred_lex, gt_pairs)
            print(
                f"\n[Step 3 Acceptance] Held-out TEST lexicon metrics: "
                f"precision={prec_lex:.4f}, recall={rec_lex:.4f} "
                f"(tp={len(pred_lex & gt_pairs)}/{len(gt_pairs)})"
            )
            # Lexicon misses paraphrased/Hinglish/obfuscated TEST violations -> recall < 1.0
            assert 0.0 < rec_lex < 0.90
