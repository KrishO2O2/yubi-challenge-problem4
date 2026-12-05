"""Tests for CalibratedIntentClassifier (TRAIN-only fit, DEV metrics, rare-intent fallback)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from voice_audit.classifier import (
    ALL_INTENT_TAGS,
    ClassifierConfig,
    train_from_datasets,
    train_intent_classifier,
)
from voice_audit.models import Event
from voice_audit.simulate import GeneratorConfig, generate_dataset
from voice_audit.tags import TaggedEvent, tagged_event


def test_classifier_trains_on_train_and_reports_dev_pr_auc_and_per_intent_pr() -> None:
    # Train strictly on TRAIN; tune thresholds strictly on DEV (never touch TEST here).
    train_ds = generate_dataset(
        "train",
        700,
        seed=42,
        config=GeneratorConfig(default_violation_rate=0.03),
    )
    dev_ds = generate_dataset(
        "dev",
        400,
        seed=42,
        config=GeneratorConfig(default_violation_rate=0.03),
    )

    clf = train_from_datasets(train_ds, dev_ds, config=ClassifierConfig(seed=42))
    assert clf.train_seconds < 10.0

    # Verify per-intent PR-AUC and precision/recall on DEV (never accuracy).
    dev_tevs = dev_ds.all_tagged_events()
    dev_probs = clf.predict_probabilities_batch([t.event for t in dev_tevs])

    print(f"\n[DEV Evaluation] Classifier trained in {clf.train_seconds:.2f}s:")
    macro_pr_aucs: list[float] = []
    for tag in ALL_INTENT_TAGS:
        y_true = np.array([1 if t.has_tag(tag) else 0 for t in dev_tevs], dtype=np.int32)
        y_prob = np.array([row[tag] for row in dev_probs], dtype=np.float64)
        spec = clf.thresholds[tag]
        preds = (y_prob >= spec.accept_threshold).astype(np.int32)
        pr_auc = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else 0.0
        base_rate = float(y_true.mean()) if len(y_true) > 0 else 0.0
        prec, rec, _, _ = precision_recall_fscore_support(
            y_true, preds, average="binary", zero_division=0
        )
        print(
            f"  {tag:24s} ({spec.polarity:11s}) "
            f"mode={clf.training_info[tag].calibration_mode:23s} "
            f"t={spec.accept_threshold:.2f} band=[{spec.band_low:.2f},{spec.band_high:.2f}) "
            f"PR-AUC={pr_auc:.3f} (base={base_rate:.3f}) P={prec:.3f} R={rec:.3f}"
        )
        if y_true.sum() >= 3:
            macro_pr_aucs.append(pr_auc)
            assert pr_auc > base_rate * 2.0, (
                f"DEV PR-AUC for {tag} ({pr_auc:.3f}) did not beat 2x base rate ({base_rate:.3f})"
            )
    assert np.mean(macro_pr_aucs) > 0.75


def test_rare_intent_graceful_fallback_for_0_1_2_positives() -> None:
    ts = datetime(2026, 12, 5, 11, 0, tzinfo=ZoneInfo("UTC")).timestamp()

    def ev(seq: int, text: str) -> Event:
        return Event(
            call_id="rare-c",
            seq=seq,
            ts=ts + seq,
            speaker="agent",
            text=text,
            meta={"customer_timezone": "UTC"},
        )

    samples: list[TaggedEvent] = []
    for i in range(12):
        tags: list[str] = []
        if i == 0:
            tags.append("tag_one")
        if i in (0, 1):
            tags.append("tag_two")
        if i in (0, 1, 2):
            tags.append("tag_three")
        text = f"utterance variant {i} " + (" ".join(tags) if tags else "neutral text")
        samples.append(tagged_event(ev(i, text), *tags))

    clf = train_intent_classifier(
        samples,
        tags=("tag_zero", "tag_one", "tag_two", "tag_three"),
        config=ClassifierConfig(seed=42, cv_folds=3),
    )

    assert clf.training_info["tag_zero"].calibration_mode == "constant_zero_fallback"
    assert clf.training_info["tag_one"].calibration_mode == "uncalibrated_lr_fallback"
    assert clf.training_info["tag_two"].calibration_mode == "calibrated_sigmoid_cv2"
    assert clf.training_info["tag_three"].calibration_mode == "calibrated_sigmoid_cv3"

    probs = clf.predict_probabilities(ev(99, "sample utterance tag_one tag_two"))
    assert probs["tag_zero"] == 0.0
    assert 0.0 <= probs["tag_one"] <= 1.0
    assert 0.0 <= probs["tag_two"] <= 1.0
    assert 0.0 <= probs["tag_three"] <= 1.0
