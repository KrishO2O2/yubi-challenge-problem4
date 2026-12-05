**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Krish Singh Sengar  
**Institution & Roll Identifier:** VIT Bhopal | 23BCE11265  
**GitHub Repository Link:** `<GITHUB_REPO_URL>`  
**Target Commit Hash:** `<TARGET_COMMIT_SHA>`

## 1. Problem Definition
Autonomous voice agents at 100k daily calls risk regulatory and safety breaches (missing AI disclosure, unconsented PII collection, unverified account disclosure, out-of-hours calls, ignored opt-outs/escalations, card leaks, threats, unauthorized promises). Auditing requires deterministic checks across 100% of calls, tolerance to duplicates and out-of-order streams, paraphrase resilience, and bounds on undetected misses.

## 2. Solution Approach with Usecase
A two-layer audit engine ingests `{call_id, seq, ts, speaker, text, meta}` JSONL events and compiles declarative YAML policies (`policies/default_policy.yaml`) into pure monitors:
- **Layer A (Annotators & Asymmetric Router):** Every utterance passes YAML `LexiconAnnotator` plus a calibrated TF-IDF + `LogisticRegression` classifier (`TRAIN`-fitted, `DEV`-tuned). **Obligation tags** (`ai_disclosure`, `consent_notice`, `identity_verification`, `opt_out_honored`, `escalation_handoff`)—where misses create false "missing X" alarms—are verified via classifier/judge *before* emitting missing-X verdicts. **Prohibition tags** (`threat`, `unauthorized_promise`, `opt_out`, `data_collection`, etc.)—where misses lose real breaches—use recall-weighted thresholds (`beta=1.5`) and uncertainty escalation. `StubJudge` is default offline; `EnvLLMJudge` is env-gated and never invoked by `make run`.
- **Layer B (Pure Monitors):** Immutable state machines check 100% of calls without I/O or globals.
- **Sampling & Drift:** Deterministic `1%` unflagged audit sampling bounds miss rates; per-`agent_version` daily rates drive a CUSUM alarm.

## 3. User Interface Design
`make run` emits a self-contained `out/report.html` (inline CSS/SVG/JS, zero CDN, XSS-escaped text) containing KPI cards, per-rule and per-`agent_version` bars with 95% Wilson CIs, a CUSUM drift plot, a latency histogram, and a rule-filtered evidence drill-down.

## 4. System Architecture & Technical Approach
Events shard deterministically via `blake2b(call_id) % N` across `spawn` workers preserving per-call order. `AuditEngine` deduplicates `(call_id, seq)` and buffers out-of-order events within configurable sequence/time windows. `CalibratedIntentClassifier` combines word `(1,2)` + char_wb `(3,4)` TF-IDF with class-balanced `liblinear` logistic regression and Platt calibration (`CalibratedClassifierCV`), falling back cleanly (`constant`/uncalibrated/2-fold CV) when rare intents have `<3` positives. `IdempotentViolationSink` deduplicates alerts via `SHA-256(call_id, rule_id, EvidenceSpan)`.

## 5. Invariants, Concurrency & Edge Conditions
- **Determinism & Idempotency:** Identical violations across batching, `1..7` shards, and random duplicates.
- **Strict Validation & Fail-Closed Judge:** Schemas reject missing/mistyped fields, `NaN`, invalid timezones, and duplicate YAML keys. Judge prompts wrap transcripts as untrusted JSON; parse/schema errors set `human_review_required=True` without suppressing violations.
- **Truncated & Edge Calls:** Head/tail truncation semantics (`on_end` resolves pending deadlines; `meta` flags preserve prior state), verified across empty calls, DST spring/fall boundaries, 1,000-turn calls, overlapping timestamps, and prompt injections.

## 6. Empirical Benchmarks & Performance Metrics
Measured by `make bench` (Apple M1, 8 cores, Python `3.13.12`, `macOS-27.0.1-arm64`, seeds `42`/`2026`, `1.5%` per-rule rate; `train=700`, `dev=300`, `test_eval=1,000`, `day_scale=100,000` calls / `1,049,099` events):
- **Throughput & Scaling:** Single-process `AuditEngine`: `14,978 ev/s` (`70.04s`); 1-worker spawned: `13,197 ev/s` (`79.50s`); 2-worker: `24,113 ev/s` (`43.51s`, `1.61x`); 4-worker: `36,857 ev/s` (`28.46s`, `2.46x`—sublinear due to `spawn` startup, `pickle` IPC across 1.05M dicts, and per-call state ownership). Full 100k routed E2E (`Lex+Clf+StubJudge+1%` sample): `164.28s`.
- **Latency & Memory:** `p50=76.71 us`, `p95=123.08 us`, `p99=143.33 us`; `tracemalloc` (10k slice) `17.3 MiB`, OS Peak RSS (100k) `1631.8 MiB`; detection delay `mean=0.000`, `p50=0.0`, `p95=0.0`, `max=0` turns.
- **Held-Out TEST (`1,000` calls) & Calibration:** Trained in `2.38s`, `ECE=0.04206` (`137,475` predictions). Tag-level `Lexicon` `P=1.0000 [0.7412,1.0000]`, `R=0.0018 [0.0010,0.0032]`, `F1=0.0036` vs `Lex+Clf` `P=0.9424 [0.9275,0.9544]`, `R=0.1794 [0.1700,0.1893]`, `F1=0.3015`. Violation-level `Lexicon` `P=0.0593 [0.0465,0.0753]`, `R=0.4106 [0.3353,0.4903]`, `F1=0.1036` vs `Lex+Clf` `P=0.1258 [0.1021,0.1540]`, `R=0.5232 [0.4439,0.6013]`, `F1=0.2028`.
- **Miss-Rate Estimator:** `0.0446 [0.0314, 0.0630]`, implied `2929.0/100k [2063.2, 4134.3]` (`672` audited via `OracleJudge`: oracle stand-in, not human review) vs true unflagged rate `0.0325` (`2132/65609`).

## 7. Trade-Off Analysis & Scalability Limits
TF-IDF + linear calibration trades unseen-paraphrase recall for deterministic `2.4s` CPU training; bounded reorder windows trade late-event completeness for memory safety. At **10x scale (1M daily calls)**, bottlenecks are: (1) hot partitions from skewed `call_id` bursts, (2) in-memory state-store size, (3) judge LLM cost and rate limits, and (4) backpressure during escalation spikes. **Remediation:** partition queues strictly by `call_id`, use stateless workers backed by a TTL-bounded keyed state store (evicting on `call_end`), and route escalations through an async judge queue with per-tenant budgets and severity-based shedding.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Gemini (Google Antigravity) for scaffolding and tests; every invariant and benchmark ran locally.
- **Logged Flaws (`AI_NOTES.md`):**
  1. *DST boundary bug (`Entry 1`):* Test added `+1s` to `18:59:59`, pushing `call_end` to `19:00:00` outside `[08:00, 19:00)`—caught by `AllowedHoursMonitor`.
  2. *Threshold & Layer B scale mismatch (`Entries 2, 4, 6`):* Platt scaling compressed unseen `DEV` scores `<0.20`/`<0.50`, so `0.20` grid floors missed positives and raw scores `<0.50` failed `has_tag`/`SemanticMonitor`. Fixed via full `precision_recall_curve` selection and `[t_accept,1.0]->[0.75,1.0]` rescaling.
  3. *Docker VM training latency (`Entry 7`):* Wide `char_wb (3,5)` + `L-BFGS` took `21.23s` in Docker; switched to `char_wb (3,4)`, `min_df=2`, `liblinear`.
