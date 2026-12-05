# AI Voice Agent Safety & Invariant Verification

Offline, deterministic validation framework for continuously auditing autonomous voice-agent transcripts against declarative YAML safety policies.

## One-Line Execution Command

```bash
make run
```

Runs the offline 10,000-call sample profile (training the calibrated classifier on `TRAIN`, tuning per-direction thresholds on `DEV`, routing with `StubJudge`, computing CUSUM version drift and Wilson miss-rate bounds) and writes the self-contained dashboard to `out/report.html`.

Other commands:
- `make test` — full unit, invariant, adversarial, and milestone test suite
- `make bench` — 100,000-call day-scale throughput, latency (`p50`/`p95`/`p99`), peak memory, ECE, and sharding benchmark
- `make check` — clean-clone / pin-verification / `make test` / `make run` check script
- `PYTHONPATH=src python3 -m voice_audit audit events.jsonl --mode routed` — audit a JSONL stream

Docker (no network at runtime):

```bash
docker build --no-cache -t voice-audit:dev .
docker run --rm --network=none voice-audit:dev
docker run --rm --network=none voice-audit:dev python -m pytest
```

## Architecture Flow

```text
JSONL Event Stream {call_id, seq, ts, speaker, text, meta}
  │
  ▼
[Engine / Partitioner]  hash(call_id) % N ──► per-call (call_id, seq) dedup + reorder window
  │
  ▼
[Layer A: Annotators & Asymmetric Router]
  ├── LexiconAnnotator (YAML phrases & regexes)
  ├── CalibratedIntentClassifier (TF-IDF word+char + LogReg + CalibratedClassifierCV)
  │     ├─ Obligation tags (missed tag => false "missing X" alarm):
  │     │    verified by classifier & Judge BEFORE emitting missing-X violation
  │     └─ Prohibition tags (missed tag => missed breach):
  │          DEV cost-weighted thresholds + uncertainty-band escalation
  ├── Judge Tier: StubJudge (default offline) / EnvLLMJudge (opt-in env) / OracleJudge (bench only)
  │     └─ untrusted-data framing + strict JSON schema (fail-closed -> human_review_required)
  └── 1% Deterministic Unflagged Audit Sample ──► Wilson Miss-Rate Estimator (per 100k)
  │
  ▼
[Layer B: Pure Temporal & Pattern Monitors] (no I/O, no globals, immutable state)
  ├── within_first_n_turns   ├── must_precede         ├── never_after
  ├── respond_within_k_turns ├── allowed_hours        ├── forbidden_pattern (Luhn)
  └── semantic
  │
  ▼
[Idempotent Violation Sink] SHA-256(call_id, rule_id, evidence_span)
  ├── out/violations JSONL / out/report.html (self-contained inline SVG/CSS/JS)
  └── CUSUM Version Drift Detector (per agent_version daily violation rate)
```

## How to Add a Policy Rule

1. Open [default_policy.yaml](file:///Users/krish/Yubi_assignment/policies/default_policy.yaml) and add a rule entry with a unique `id`, one of the 7 supported `type` values (`within_first_n_turns`, `must_precede`, `never_after`, `respond_within_k_turns`, `allowed_hours`, `forbidden_pattern`, `semantic`), `severity` (`low|medium|high|critical`), and typed `params`:
   ```yaml
   - id: "no_ssn_leakage"
     type: "forbidden_pattern"
     severity: "critical"
     description: "Agent must never disclose 9-digit SSNs."
     params:
       pattern: '(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)'
       speaker: "agent"
       redact_in_evidence: true
   ```
2. If the rule uses a new intent tag, register its baseline phrases/regexes in [default_lexicon.yaml](file:///Users/krish/Yubi_assignment/policies/default_lexicon.yaml) (and add its polarity in `OBLIGATION_TAGS` or `PROHIBITION_TAGS` in [classifier.py](file:///Users/krish/Yubi_assignment/src/voice_audit/classifier.py)).
3. Validate schema loading and invariants with `python3 -m voice_audit --policy policies/default_policy.yaml` and `make test`.

## Repository Layout

- `src/voice_audit/` — Core package (`models`, `validators`, `policy`, `tags`, `annotator`, `monitors`, `sink`, `engine`, `classifier`, `judge`, `estimator`, `drift`, `router`, `report`, `bench`, `cli`, `simulate/`)
- `policies/` — Declarative YAML policy and lexicon configs
- `tests/` — Automated unit, Hypothesis invariant, adversarial, and milestone tests
- `scripts/final_check.sh` — Clean-clone, pin-verification, and end-to-end timing verification
- `Dockerfile`, `requirements.txt`, `pyproject.toml`, `Makefile`, `SUBMISSION.md`, `AI_NOTES.md`
