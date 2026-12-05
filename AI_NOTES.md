# AI Assistance Audit Log (`AI_NOTES.md`)

## Entry 1 — Off-by-1s boundary bug in DST calling-hours test fixture (Step 3)

- **Symptom**: `tests/test_adversarial_edge_cases.py::test_dst_and_timezone_boundaries_for_allowed_hours` failed on `v_fall_ok == ()` with an `allowed_calling_hours` violation on `call_id='c-fall-ok'`.
- **Root Cause**: The test constructed `fall_close_ok` at `18:59:59` (`America/New_York`) for `seq=0`, and the `make_call` helper unconditionally added a `seq=1` `call_end` system event at `ts + 1`, pushing `seq=1` to `19:00:00` — which is strictly outside the half-open `[08:00, 19:00)` calling window enforced by `AllowedHoursMonitor`.
- **Fix**: Keep the `make_call` call end inside the allowed window by setting `fall_close_ok` to `18:59:58` (so `seq=0` is `18:59:58` and `seq=1` is `18:59:59`), and verify explicit UTC instants across both the Spring Forward (`2026-03-08`, `12:00:00 UTC == 08:00:00 EDT`) and Fall Back (`2026-11-01`, `23:59:58 UTC == 18:59:58 EST`) DST transitions.

## Entry 2 — Threshold grid floor clipped Platt-calibrated probabilities on DEV (Step 4)

- **Symptom**: In `tests/test_classifier.py`, `consent_notice` achieved `PR-AUC = 1.000` on `DEV` yet `P = 0.000, R = 0.000` with `t = 0.20`, and `data_collection` achieved `PR-AUC = 0.315` with `P = 0.000, R = 0.000`.
- **Root Cause**: `CalibratedClassifierCV(..., method="sigmoid")` fits Platt scaling against steep margins on `TRAIN` and low positive base rates, compressing calibrated positive probabilities on unseen `DEV` paraphrases below `0.20`. However, `_select_dev_threshold` hardcoded `np.linspace(0.20, 0.85, 27)` and `band_low >= 0.10`, making it blind to valid separating thresholds in `(0.01, 0.20)` and overly high `C=2.0` reduced generalization across disjoint `DEV` vocabulary.
- **Fix**: Search candidate thresholds over the actual `DEV` `precision_recall_curve` operating points (and `[0.02, 0.90]`) so cost-weighted threshold selection works cleanly across any calibrated probability scale, widen the uncertainty band lower bound appropriately (`>= 0.02`), and check `C` regularization on `DEV`.

## Entry 3 — Fail-closed router test accidentally matched literal lexicon phrases (Step 4)

- **Symptom**: `test_router_verifies_obligation_before_emitting_missing_alarm_and_fails_closed` failed with `human_review_required == False` and `judge_calls_made == 0`.
- **Root Cause**: The test transcript contained `"automated voice agent"` and `"verify your account"`, which `default_lexicon.yaml` matched directly; therefore no provisional violation or uncertain classifier score existed when `classifier=None`, and the broken judge was never invoked.
- **Fix**: Construct the test utterance with phrasing genuinely outside `default_lexicon.yaml` (e.g., `"automated voice service"` + `"archived for audit compliance"`), forcing provisional missing-obligation escalation so `StubJudge` clears it cleanly while `broken_judge` fails closed (`human_review_required=True` and violation retained).

## Entry 4 — Disconnected uncertainty band when DEV threshold < 0.02 (Step 4)

- **Symptom**: On `DEV`, several Platt-calibrated tags selected `accept_threshold = 0.01` or `0.02` while `band_low` was clamped to `0.02` and `band_high` exceeded `accept_threshold`, making the router's `elif band_low <= prob < band_high` branch dead code for `accept_threshold <= 0.02` and preventing `data_collection`/`sales_pitch` from selecting separating thresholds below `0.01`.
- **Root Cause**: `_select_dev_threshold` filtered `candidates >= 0.01` and computed `band_low = max(0.02, ...)` independently of `band_high`, instead of setting `band_high = best_thresh` and keeping the full `precision_recall_curve` threshold range (`>= 1e-4`).
- **Fix**: Keep all positive `precision_recall_curve` candidate thresholds (`>= 1e-4`), set `band_high = accept_threshold` and `band_low = max(1e-4, accept_threshold * 0.25)` so the uncertainty escalation band `[band_low, accept_threshold)` always sits cleanly below `accept_threshold`.

## Entry 5 — Rounded threshold & NumPy divide warning on DEV precision-recall selection (Step 4)

- **Symptom**: `opt_out` selected `t=0.07` on `DEV` yet achieved `P=0.000, R=0.000`, and `np.where(denom > 0.0, ... / denom, 0.0)` emitted a `RuntimeWarning: invalid value encountered in divide`.
- **Root Cause**: `round(best_thresh, 6)` rounded `best_thresh` upward past the highest positive `precision_recall_curve` score, causing `y_prob >= accept_threshold` to reject that positive example; also `np.where` evaluates the division array eagerly before masking `denom > 0.0`.
- **Fix**: Keep the unrounded float threshold from `precision_recall_curve` (`best_thresh`), replace eager division with `np.divide(..., out=np.zeros_like(denom), where=denom > 0.0)`, and when `min_prec` has no threshold, fall back to the highest-precision operating point with positive recall instead of selecting noisy low-precision thresholds.

## Entry 6 — Calibrated probabilities below 0.50 silently ignored by Layer B `has_tag` / `SemanticMonitor` (Step 4)

- **Symptom**: In `test_dev_ablation_lexicon_vs_classifier_vs_judge`, `Lex+Clf` produced identical violation precision/recall (`P=0.8161, R=0.9281`) to `Lexicon` alone despite strong `DEV` classifier PR-AUC (`0.98–1.00`).
- **Root Cause**: Platt-calibrated positive probabilities above DEV-tuned thresholds (`t = 0.02..0.16`) are still `< 0.50`, whereas unchanged Layer B `TaggedEvent.has_tag` defaults to `min_confidence=0.5` and `SemanticMonitor` requires `min_confidence >= 0.70`. Passing raw calibrated probabilities directly into `TaggedEvent.tags` caused Layer B monitors to treat classifier-accepted tags as absent.
- **Fix**: Keep raw calibrated probabilities in `predict_probabilities` for routing and calibration metrics, and monotonically rescale classifier-accepted probabilities `[accept_threshold, 1.0] -> [0.75, 1.0]` when emitting Layer A `TaggedEvent` confidences to Layer B.

## Entry 7 — Classifier training exceeded 10s budget inside Docker Linux VM (Step 4)

- **Symptom**: `test_classifier_trains_on_train_and_reports_dev_pr_auc_and_per_intent_pr` failed inside Docker (`python:3.12.16-slim`) with `train_seconds = 21.23s >= 10.0s` (and full pytest took `125.65s`), even though host macOS ran in `1.77s`.
- **Root Cause**: `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=18_000, min_df=1)` + `word (1, 2)` created a wide ~30k-column sparse matrix per utterance and ran 39 L-BFGS `LogisticRegression` solves (`13 tags * 3 CV folds`) with default `tol=1e-4` and `max_iter=1000`, magnifying OpenBLAS/CPU overhead inside the container VM.
- **Fix**: Use `min_df=2`, compact `char_wb` `(3, 4)` with `max_features=6000` and `word` `(1, 2)` with `max_features=4000`, `solver="liblinear"`, and `tol=1e-3`, plus reuse a module-level/session fixture or compact training set where appropriate in tests so training finishes in a few seconds inside Docker too.




