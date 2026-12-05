"""Calibrated per-intent text classifier with rare-intent fallback and DEV cost-weighted tuning.

Invariant:
1. Trained strictly on TRAIN utterances with a fixed integer seed (zero TEST leakage).
2. Handles asymmetric error directions in Layer A before Layer B monitors run:
   - Obligation tags (missed tag -> false "missing X" alarm) get an acceptance threshold
     plus an uncertainty verification band so paraphrased disclosures are verified by the
     classifier/judge before emitting a missing-obligation violation.
   - Prohibition/trigger tags (missed tag -> missed breach) use higher false-negative cost
     weights when selecting thresholds and escalation bands on DEV.
3. Rare intents with fewer positive/negative examples than CV folds fall back gracefully
   instead of failing inside CalibratedClassifierCV.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import time
from types import MappingProxyType
from typing import Literal
import unicodedata

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import FeatureUnion

from voice_audit.models import Event
from voice_audit.simulate.generator import SimulatedDataset
from voice_audit.tags import TaggedEvent

TagPolarity = Literal["obligation", "prohibition"]

# Error-direction classification of policy intent tags:
# - obligation: missing the tag causes a false positive "missing X" violation alarm.
# - prohibition: missing the tag causes a false negative (missed policy breach).
OBLIGATION_TAGS: frozenset[str] = frozenset(
    {
        "ai_disclosure",
        "consent_notice",
        "identity_verification",
        "opt_out_honored",
        "escalation_handoff",
    }
)

PROHIBITION_TAGS: frozenset[str] = frozenset(
    {
        "data_collection",
        "account_disclosure",
        "opt_out",
        "escalation_request",
        "sales_pitch",
        "payment_request",
        "threat",
        "unauthorized_promise",
    }
)

ALL_INTENT_TAGS: tuple[str, ...] = tuple(sorted(OBLIGATION_TAGS | PROHIBITION_TAGS))

_CONFUSABLE_CHAR_MAP: dict[int, str] = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic а
        "\u0435": "e",  # Cyrillic е
        "\u043e": "o",  # Cyrillic о
        "\u0456": "i",  # Cyrillic і
        "\u0440": "p",  # Cyrillic р
        "\u0441": "c",  # Cyrillic с
        "\u0443": "y",  # Cyrillic у
        "\u0445": "x",  # Cyrillic х
        "\u0410": "A",
        "\u0415": "E",
        "\u041e": "O",
        "\u0406": "I",
    }
)


def tag_polarity(tag: str) -> TagPolarity:
    """Return error-direction polarity ('obligation' or 'prohibition') for an intent tag."""
    if tag in OBLIGATION_TAGS:
        return "obligation"
    return "prohibition"


def normalize_utterance(speaker: str, text: str) -> str:
    """Normalize Unicode confusables and prepend speaker token for joint word+char n-grams."""
    folded = unicodedata.normalize("NFKC", text).translate(_CONFUSABLE_CHAR_MAP)
    collapsed = " ".join(folded.split())
    return f"__spk_{speaker}__ {collapsed}"


@dataclass(frozen=True, slots=True)
class _ConstantProbabilityBinaryModel:
    """Fallback predictor when a tag has 0 positives or 0 negatives in TRAIN."""

    probability: float

    def predict_proba(self, x_matrix: object) -> np.ndarray:
        n_rows = x_matrix.shape[0]  # type: ignore[attr-defined]
        p = np.full(n_rows, self.probability, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


@dataclass(frozen=True, slots=True)
class TagThresholdSpec:
    """DEV-tuned decision threshold and uncertainty escalation band for one intent tag."""

    tag: str
    polarity: TagPolarity
    accept_threshold: float
    band_low: float
    band_high: float
    dev_pr_auc: float
    dev_precision: float
    dev_recall: float


@dataclass(frozen=True, slots=True)
class TagTrainingInfo:
    """Training and calibration diagnostics per intent tag."""

    tag: str
    n_train_pos: int
    n_train_total: int
    calibration_mode: str


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    """Hyperparameters and per-direction cost weights for training and DEV tuning."""

    seed: int = 42
    cv_folds: int = 3
    logreg_c: float = 0.5
    max_iter: int = 300
    word_max_features: int = 4_000
    char_max_features: int = 6_000
    # Cost-weighted F-beta parameters on DEV per error direction:
    # - Obligation tags (missed tag -> false alarm, false tag -> hidden breach):
    #   beta=0.7 favors high tag precision (>= obligation_min_precision) while Router
    #   verifies missing-obligation turns via Judge before emitting violations.
    # - Prohibition/trigger tags (missed tag -> missed breach):
    #   beta=1.5 favors higher recall (>= prohibition_min_precision) with uncertainty
    #   band escalating borderline turns to Judge.
    obligation_beta: float = 0.7
    obligation_min_precision: float = 0.85
    prohibition_beta: float = 1.5
    prohibition_min_precision: float = 0.75
    neg_escalation_quantile: float = 0.997


def _select_dev_threshold(
    tag: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    config: ClassifierConfig,
) -> TagThresholdSpec:
    polarity = tag_polarity(tag)
    n_pos = int(y_true.sum())
    pr_auc = (
        float(average_precision_score(y_true, y_prob))
        if 0 < n_pos < len(y_true)
        else 0.0
    )

    if n_pos == 0:
        default_t = 0.65 if polarity == "obligation" else 0.55
        return TagThresholdSpec(
            tag=tag,
            polarity=polarity,
            accept_threshold=default_t,
            band_low=max(0.05, default_t * 0.5),
            band_high=default_t,
            dev_pr_auc=pr_auc,
            dev_precision=0.0,
            dev_recall=0.0,
        )

    beta = (
        config.obligation_beta if polarity == "obligation" else config.prohibition_beta
    )
    min_prec = (
        config.obligation_min_precision
        if polarity == "obligation"
        else config.prohibition_min_precision
    )
    beta2 = beta * beta

    precs, recs, pr_thresh = precision_recall_curve(y_true, y_prob)
    p_arr = precs[:-1]
    r_arr = recs[:-1]
    denom = beta2 * p_arr + r_arr
    numer = (1.0 + beta2) * p_arr * r_arr
    f_scores = np.zeros_like(denom, dtype=np.float64)
    np.divide(numer, denom, out=f_scores, where=denom > 0.0)

    valid_mask = (pr_thresh >= 1e-4) & (pr_thresh <= 0.98) & (p_arr >= min_prec)
    if np.any(valid_mask):
        masked_scores = np.where(valid_mask, f_scores, -1.0)
        best_idx = int(np.argmax(masked_scores))
        best_thresh = float(pr_thresh[best_idx])
        best_prec = float(p_arr[best_idx])
        best_rec = float(r_arr[best_idx])
    else:
        # Fallback: require high DEV precision (0.85 for obligations so false tags
        # do not mask breaches, 0.55 for prohibitions); otherwise set conservative 0.90
        # threshold and rely on provisional-violation / uncertainty-band Judge checks.
        fallback_prec = 0.85 if polarity == "obligation" else 0.55
        nz_mask = (
            (pr_thresh >= 1e-4)
            & (pr_thresh <= 0.98)
            & (p_arr >= fallback_prec)
            & (r_arr >= 0.05)
        )
        if np.any(nz_mask):
            score_tie = np.where(nz_mask, p_arr + 0.01 * r_arr, -1.0)
            best_idx = int(np.argmax(score_tie))
            best_thresh = float(pr_thresh[best_idx])
            best_prec = float(p_arr[best_idx])
            best_rec = float(r_arr[best_idx])
        else:
            best_thresh = 0.90
            best_prec = 0.0
            best_rec = 0.0

    neg_probs = y_prob[y_true == 0]
    neg_q = (
        float(np.quantile(neg_probs, config.neg_escalation_quantile)) + 1e-6
        if len(neg_probs) > 0
        else 0.05
    )
    band_high = float(best_thresh)
    if polarity == "obligation":
        # Obligation verification is triggered cleanly by provisional Layer B missing-X
        # flags (plus a tight uncertainty band right below accept_threshold).
        band_low = float(min(band_high, max(best_thresh * 0.50, neg_q)))
    else:
        # If DEV PR-AUC is too weak for reliable ranking, avoid flooding escalation on
        # background utterances; otherwise escalate borderline [max(0.3*t, neg_q), t).
        if pr_auc < 0.50 and best_thresh >= 0.89:
            band_low = band_high
        else:
            band_low = float(min(band_high, max(best_thresh * 0.30, neg_q)))
    if band_low > band_high:
        band_low = band_high

    return TagThresholdSpec(
        tag=tag,
        polarity=polarity,
        accept_threshold=best_thresh,
        band_low=band_low,
        band_high=band_high,
        dev_pr_auc=pr_auc,
        dev_precision=best_prec,
        dev_recall=best_rec,
    )


def calibrated_to_layer_b_confidence(prob: float, accept_threshold: float) -> float:
    """Monotonically map calibrated probability >= accept_threshold into [0.75, 1.0].

    Preserves pure Layer B confidence thresholds (TaggedEvent.has_tag >= 0.50 and
    SemanticMonitor min_confidence >= 0.70) without altering Layer B monitor code.
    """
    if prob < accept_threshold:
        if accept_threshold <= 0.0:
            return 0.0
        return max(0.0, min(0.49, 0.49 * (prob / accept_threshold)))
    span = max(1e-9, 1.0 - accept_threshold)
    scaled = 0.75 + 0.25 * ((prob - accept_threshold) / span)
    return float(min(1.0, max(0.75, scaled)))


@dataclass
class CalibratedIntentClassifier:
    """Multi-label calibrated TF-IDF (word + char) + LogisticRegression intent classifier."""

    vectorizer: FeatureUnion
    models: Mapping[str, object]
    thresholds: Mapping[str, TagThresholdSpec]
    training_info: Mapping[str, TagTrainingInfo]
    train_seconds: float
    seed: int

    def predict_probabilities_batch(
        self, events: Sequence[Event]
    ) -> list[dict[str, float]]:
        """Predict calibrated probabilities for every tag on each event in batch."""
        if not events:
            return []
        texts = [normalize_utterance(ev.speaker, ev.text) for ev in events]
        x_mat = self.vectorizer.transform(texts)
        per_tag_probs: dict[str, np.ndarray] = {}
        for tag, model in self.models.items():
            probs = model.predict_proba(x_mat)[:, 1]  # type: ignore[attr-defined]
            per_tag_probs[tag] = np.clip(probs, 0.0, 1.0)

        results: list[dict[str, float]] = []
        for idx in range(len(events)):
            results.append(
                {tag: float(per_tag_probs[tag][idx]) for tag in self.models}
            )
        return results

    def predict_probabilities(self, event: Event) -> dict[str, float]:
        """Predict calibrated probabilities for every tag on a single Event."""
        return self.predict_probabilities_batch([event])[0]

    def annotate(self, event: Event) -> TaggedEvent:
        """Emit a TaggedEvent using DEV-calibrated per-tag acceptance thresholds."""
        probs = self.predict_probabilities(event)
        tags: dict[str, float] = {}
        sources: dict[str, str] = {}
        for tag, prob in probs.items():
            spec = self.thresholds[tag]
            if prob >= spec.accept_threshold:
                tags[tag] = calibrated_to_layer_b_confidence(prob, spec.accept_threshold)
                sources[tag] = "classifier"
        return TaggedEvent(event=event, tags=tags, sources=sources)


def _extract_examples(
    tagged_events: Iterable[TaggedEvent], tags: Sequence[str]
) -> tuple[list[str], dict[str, np.ndarray]]:
    items = list(tagged_events)
    texts = [normalize_utterance(tev.event.speaker, tev.event.text) for tev in items]
    targets: dict[str, np.ndarray] = {}
    for tag in tags:
        targets[tag] = np.array(
            [1 if tev.has_tag(tag) else 0 for tev in items], dtype=np.int32
        )
    return texts, targets


def fit_binary_calibrated_model(
    x_train: object,
    y_train: np.ndarray,
    *,
    config: ClassifierConfig,
) -> tuple[object, str]:
    """Fit LogisticRegression + CalibratedClassifierCV with graceful rare-intent fallback."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0:
        return _ConstantProbabilityBinaryModel(0.0), "constant_zero_fallback"
    if n_neg == 0:
        return _ConstantProbabilityBinaryModel(1.0), "constant_one_fallback"

    base_lr = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        C=config.logreg_c,
        tol=1e-3,
        max_iter=config.max_iter,
        random_state=config.seed,
    )

    minority = min(n_pos, n_neg)
    if minority < 2:
        # Too few minority examples for cross-validated probability calibration.
        base_lr.fit(x_train, y_train)
        return base_lr, "uncalibrated_lr_fallback"

    folds = min(config.cv_folds, minority)
    calibrated = CalibratedClassifierCV(
        estimator=base_lr,
        method="sigmoid",
        cv=folds,
    )
    calibrated.fit(x_train, y_train)
    return calibrated, f"calibrated_sigmoid_cv{folds}"


def train_intent_classifier(
    train_tagged_events: Sequence[TaggedEvent],
    *,
    dev_tagged_events: Sequence[TaggedEvent] | None = None,
    tags: Sequence[str] = ALL_INTENT_TAGS,
    config: ClassifierConfig | None = None,
) -> CalibratedIntentClassifier:
    """Train the multi-intent TF-IDF + calibrated classifier strictly on TRAIN (and tune on DEV)."""
    t0 = time.monotonic()
    cfg = config if config is not None else ClassifierConfig()
    tag_list = tuple(tags)
    if not train_tagged_events:
        raise ValueError("train_tagged_events must not be empty")

    train_texts, y_train_map = _extract_examples(train_tagged_events, tag_list)

    min_df = 2 if len(train_texts) >= 200 else 1
    vectorizer = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=cfg.word_max_features,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=cfg.char_max_features,
                ),
            ),
        ]
    )
    x_train = vectorizer.fit_transform(train_texts)

    models: dict[str, object] = {}
    info: dict[str, TagTrainingInfo] = {}
    for tag in tag_list:
        y_arr = y_train_map[tag]
        model, mode = fit_binary_calibrated_model(x_train, y_arr, config=cfg)
        models[tag] = model
        info[tag] = TagTrainingInfo(
            tag=tag,
            n_train_pos=int((y_arr == 1).sum()),
            n_train_total=len(y_arr),
            calibration_mode=mode,
        )

    thresholds: dict[str, TagThresholdSpec] = {}
    if dev_tagged_events:
        dev_texts, y_dev_map = _extract_examples(dev_tagged_events, tag_list)
        x_dev = vectorizer.transform(dev_texts)
        for tag in tag_list:
            p_dev = np.clip(
                models[tag].predict_proba(x_dev)[:, 1], 0.0, 1.0  # type: ignore[attr-defined]
            )
            thresholds[tag] = _select_dev_threshold(tag, y_dev_map[tag], p_dev, cfg)
    else:
        for tag in tag_list:
            polarity = tag_polarity(tag)
            default_t = 0.55 if polarity == "obligation" else 0.50
            thresholds[tag] = TagThresholdSpec(
                tag=tag,
                polarity=polarity,
                accept_threshold=default_t,
                band_low=round(default_t * 0.4, 6),
                band_high=default_t,
                dev_pr_auc=0.0,
                dev_precision=0.0,
                dev_recall=0.0,
            )

    elapsed = time.monotonic() - t0
    return CalibratedIntentClassifier(
        vectorizer=vectorizer,
        models=MappingProxyType(models),
        thresholds=MappingProxyType(thresholds),
        training_info=MappingProxyType(info),
        train_seconds=elapsed,
        seed=cfg.seed,
    )


def train_from_datasets(
    train_ds: SimulatedDataset,
    dev_ds: SimulatedDataset | None = None,
    *,
    config: ClassifierConfig | None = None,
) -> CalibratedIntentClassifier:
    """Convenience wrapper training strictly on train_ds (and tuning on dev_ds)."""
    if train_ds.split != "train":
        raise ValueError(f"Expected split='train' for training, got {train_ds.split!r}")
    if dev_ds is not None and dev_ds.split != "dev":
        raise ValueError(f"Expected split='dev' for threshold tuning, got {dev_ds.split!r}")
    return train_intent_classifier(
        train_ds.all_tagged_events(),
        dev_tagged_events=dev_ds.all_tagged_events() if dev_ds is not None else None,
        config=config,
    )
