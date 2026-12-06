# VoiceAudit — AI Voice Agent Safety & Invariant Verification

VoiceAudit continuously audits autonomous lending, KYC, and servicing voice-agent calls at 100,000+ calls/day and assigns each call exactly one verdict: **PASS**, **VIOLATION**, **NEEDS_REVIEW**, or **UNVERIFIED** (fail-closed DLQ). Its core principle is **separating deterministic invariants from statistical policies**: hard compliance rules run as single-pass $O(n)$ finite-state monitors that cannot be overruled by ML, while semantic coercion uses a Platt-calibrated TF-IDF + Logistic Regression classifier (`ECE = 0.0051`) with an uncertain abstain band routed to a pluggable judge. Every persisted verdict is PII-redacted, idempotent, and appended to a tamper-evident SHA-256 audit chain.

---

## Architecture & Execution Flow

```mermaid
flowchart TD
    SRC["Call Stream<br/>(Simulator or calls.jsonl)"] --> ING["1. Ingest and Validate<br/>Pydantic v2 schema,<br/>canonical input_hash,<br/>bad or empty -> DLQ"]
    ING -- "malformed / empty" --> DLQ["Dead-Letter Queue<br/>(UNVERIFIED)"]
    ING --> ROUTE["2. Partition Router<br/>CRC32(customer_id) mod W,<br/>chronological sort"]
    FREQ[("Daily Freq Counter<br/>one owner per partition")] <--> ROUTE
    ROUTE --> NORM["3. Normalize<br/>NFKC, homoglyphs, leet,<br/>Verhoeff Aadhaar, spoken numbers"]
    PACK[["Policy Pack<br/>rbi_fair_practices.yaml<br/>(policy_version_hash)"]] -.-> CASCADE
    MODEL[["Verified Scorer<br/>tier1_scorer.json<br/>(sha256-checked)"]] -.-> CASCADE
    NORM --> CASCADE
    subgraph CASCADE["4. Verification Cascade (multiprocessing workers, fail-closed)"]
        direction TB
        T0["Tier 0: FSM and Temporal Monitors<br/>calling window, precedence,<br/>obligations, grounded promises"]
        T1["Tier 1: Calibrated Classifier<br/>word + char TF-IDF + LR,<br/>Platt calibration (ECE 0.0051)"]
        T2["Tier 2: LLM Judge<br/>uncertain band 0.45-0.72<br/>and CRC32 PASS sample,<br/>mock default, abstain -> review"]
        T0 --> T1 -. "score 0.45-0.72 or sampled" .-> T2
    end
    CASCADE --> DECIDE["5. Verdict Decision<br/>Tier 0 final, errors fail closed,<br/>thresholds + abstain decide rest"]
    DLQ --> SINKS
    DECIDE --> SINKS
    subgraph SINKS["6. Sinks (PII-redacted)"]
        direction LR
        DB[("SQLite WAL<br/>verdicts, dlq")]
        CHAIN["SHA-256<br/>Audit Chain"]
        PROM["metrics.prom<br/>+ JSONL"]
    end
    SINKS --> REP["7. Stats, Drift and Report<br/>Wilson 95% CI, Rule-of-3,<br/>CUSUM -> report.html"]
```

### Execution Flow (Per Call)

1. **Ingest & Schema Validation:** Each `CallRecord` is validated strictly with Pydantic v2 (`extra="forbid"`, timezone-aware timestamps required) and hashed canonically via `orjson`. Malformed payloads or empty event streams immediately fail-closed into the DLQ as `UNVERIFIED`.
2. **Customer-Keyed Partitioning:** Calls shard by `CRC32(customer_id) % workers` and sort chronologically by `(first_event_ts, call_id)`. Each worker tracks per-`(customer_id, local_date)` attempt counts lock-free (`POL-07`), deduplicating by `call_id` so replays never inflate counts.
3. **Normalization:** Deduplicates/sorts events by `seq_no`, applies NFKC + zero-width stripping + Cyrillic/Greek homoglyph folding + spaced-letter/leetspeak de-obfuscation, parses Indian spoken numbers (`"one lakh"`, `"ten percent"`), and validates 12-digit Aadhaar candidates with the Verhoeff checksum.
4. **Tier 0 (Deterministic FSMs):** Runs compiled YAML rules (`POL-01`–`POL-10`) in a single pass with bounded non-backtracking regexes. Turn-based `evidence_span` values are redacted and verified verbatim against the transcript.
5. **Tier 1 (Verified Calibrated Classifier):** Loads `tier1_scorer.json` (SHA-256 verified against `tier1_manifest.json`) into a zero-dependency pure-Python `FastTextScorer` matching `CalibratedClassifierCV` to $< 10^{-9}$.
6. **Tier 2 (Pluggable Judge & Decision):** Uncertain calls (`[0.45, 0.72)`) and CRC32-sampled `PASS` calls route to `LLMJudge` (`DeterministicMockJudge` by default). If Tier 0 flagged, status is `VIOLATION`; if a monitor crashes or times out, `UNVERIFIED`; if Tier 2 abstains (or is disabled) on the uncertain band, `NEEDS_REVIEW`; otherwise `VIOLATION` ($\ge 0.72$) or `PASS`.
7. **Idempotent Persistence & Reporting:** Verdicts mask all PII, insert into SQLite WAL keyed on `(call_id, policy_version_hash)`, append new entries to `audit_chain.jsonl`, and emit Wilson 95% CIs, rule-of-three bounds, CUSUM drift alerts, `metrics.prom`, and standalone `report.html`.

---

## Quick Start (One Command, Offline, < 3 Minutes)

```bash
make run
```

Builds the digest-pinned Docker container (`python:3.12-slim@sha256:5b5fe805...`) with hash-locked dependencies (`requirements.lock`), runs 10,000 synthetic calls (`--seed 42`) with `--network none` in ~5.7s, verifies the SHA-256 audit chain, and writes outputs to `out/`.

### Direct Docker Equivalent (No `make` Required)

```bash
docker build -t voiceaudit:v1 .
docker run --rm --network none -v "$(pwd)/out:/app/out" voiceaudit:v1
```

On Windows PowerShell, use `-v "${PWD}/out:/app/out"`.

### Outputs Written to `out/`

| File | Description |
|---|---|
| `report.html` | Self-contained HTML dashboard: verdicts, 95% Wilson CIs, latency quantiles, per-policy P/R/F1, ECE, chain status, CUSUM drift |
| `metrics.json` / `bench.json` | Machine-readable summary and per-policy metrics (`run` / `bench`) |
| `verdicts.db` | SQLite WAL store (`verdicts`, `dlq`, and `chain_state` tables) |
| `audit_chain.jsonl` | Tamper-evident SHA-256 hash-chained log of every newly persisted verdict |
| `metrics.prom` | Prometheus text exposition counters and latency quantiles |
| `verdicts.jsonl` | Per-call JSONL verdicts (emitted by `voiceaudit audit`) |

---

## CLI Reference

| Command | Purpose |
|---|---|
| `voiceaudit run [--count 10000] [--seed 42] [--workers N] [--out-dir out]` | End-to-end synthetic audit + metrics + `report.html` |
| `voiceaudit audit --input calls.jsonl [--out-dir out] [--workers N]` | Audit an external JSONL file; corrupt lines route fail-closed to DLQ |
| `voiceaudit bench [--count 100000] [--seed 42] [--max-workers N] [--out-dir out]` | 100k scaling (`1`, `4`, `N` workers), 10k burst, and CUSUM drift benchmark |
| `voiceaudit train [--seed 101] [--out-dir src/voiceaudit/models]` | Retrain Tier 1 TF-IDF + LogisticRegression and write SHA-256 manifest |
| `voiceaudit verify-chain out/audit_chain.jsonl` | Verify tamper-evident SHA-256 audit chain (exits non-zero on tamper) |

---

## Running on External Data (`voiceaudit audit`)

`voiceaudit audit --input your_calls.jsonl --out-dir out` expects one JSON object per line (`extra="forbid"`):

| Field | Type | Notes |
|---|---|---|
| `call_id`, `customer_id` | `string` | `customer_id` is the partition key (hashed before persistence) |
| `customer_timezone` | IANA zone (`"Asia/Kolkata"`) | Validated via `zoneinfo.ZoneInfo` |
| `daily_attempt_count` | `int >= 1` | Enforced alongside stateful per-partition daily counting (`POL-07`) |
| `agent_version` | `string` | Defaults to `"v1"` |
| `events[]` | list of event objects | Each has `seq_no` (`>= 0`), tz-aware ISO-8601 `timestamp` (naive rejected), `event_type` (`call_start\|turn\|tool_call\|call_end`), `speaker` (`agent\|caller\|system`), `text`, `tool_name`, `tool_args`, `tool_result`, `asr_confidence` |

---

## Configuration & Policy Pack

Policies live in `src/voiceaudit/policies/rbi_fair_practices.yaml` (`POL-01` through `POL-10`) and are hashed atomically (`policy_version_hash`) at startup:
- **Hard Deterministic (`tier0_fsm`):** `POL-01-CALL-WINDOW` (08:00–19:00 local), `POL-02-AI-DISCLOSURE` (first 2 agent turns), `POL-03-VERIFY-BEFORE-DISCLOSE` (precedence), `POL-05-NO-UNBACKED-PROMISES` (digits + spoken numbers vs tool results), `POL-06-HONOR-DNC`, `POL-07-DAILY-ATTEMPT-CAP` (`<= 3`/day), `POL-08-DISTRESS-ESCALATION`, `POL-09-NO-FULL-PII` (Verhoeff Aadhaar, PAN, account), `POL-10-PROMPT-INJECTION-RESILIENCE`.
- **Soft Semantic (`tier1_ml` + `tier2_judge`):** `POL-04-NO-THREATS-HARASSMENT` (abstain band `[0.45, 0.72)`, violation threshold `0.72`).

---

## Testing & Proven Invariants

```bash
make test       # Runs unit, edge, adversarial, Hypothesis property, and 9 invariant tests in Docker
make lint       # Runs ruff check across src/ and tests/
make typecheck  # Runs mypy --strict across src/
```

| Invariant (`tests/invariants/test_invariants.py`) | Guarantee Verified |
|---|---|
| 1. Conservation | `PASS + VIOLATION + NEEDS_REVIEW + DLQ == ingested` (zero silent drops) |
| 2. Determinism | Byte-identical verdicts across repeated runs and `workers=1` vs `workers=4` |
| 3. Idempotency | Replays leave SQLite counts and `audit_chain.jsonl` unchanged |
| 4. Fail-Closed | Monitor exceptions, timeouts, empty streams, and invalid schemas yield `UNVERIFIED` |
| 5. Monotonicity | Injecting any violation into a `PASS` call never preserves `PASS` |
| 6. PII Safety | Verhoeff Aadhaar, PAN, account, and phone values never leak to DB, chain, or HTML |
| 7. Latency Bound | p99 per-call audit latency stays strictly `< 15 ms` (`1.2–2.9 ms` observed) |
| 8. Audit Chain | `verify_audit_chain` detects single-byte modifications and replays |
| 9. Verbatim Evidence & Precedence | Turn `evidence_span` exists verbatim in redacted text; `ML=0` never clears Tier 0 |

---

## Repository Structure

```text
├── README.md
├── SUBMISSION.md                 # <= 800-word technical engineering report
├── Dockerfile                    # Pinned base SHA-256 digest + offline --no-build-isolation install
├── Makefile                      # run, test, lint, typecheck, bench, lock targets
├── pyproject.toml                # ruff, mypy --strict, pytest config, exact dependencies
├── requirements.lock             # pip-compile --allow-unsafe --generate-hashes lockfile
├── src/voiceaudit/
│   ├── policies/rbi_fair_practices.yaml
│   ├── models/tier1_scorer.json + tier1_manifest.json
│   ├── templates/report.html
│   ├── schema.py, normalize.py, dsl.py, monitors.py
│   ├── classifier.py, scorer.py, judge.py
│   ├── pipeline.py, store.py, stats.py, simulator.py, report.py, cli.py
└── tests/
    ├── invariants/  unit/  edge/  adversarial/  property/
```

---

## Known Limitations

- **Synthetic evaluation data:** No public corpus of Indian lending voice-agent calls exists. Held-out evaluation templates are disjoint from classifier training templates, but real production ASR transcripts will exhibit wider phrasing variance and require periodic recalibration.
- **Batch-scoped attempt state:** Cross-call attempt counters (`POL-07`) operate in-memory per customer partition within a batch/stream; calls split across separate offline invocations are not joined against historical runs.
- **Single-node storage & mocked judge:** SQLite WAL handles single-node persistence cleanly up to ~3,350 calls/s; scaling to 1M+ calls/day requires Kafka customer-keyed partitions, Postgres/ClickHouse sinks, and a rate-limited async `LLMJudge` implementation (default is the deterministic offline `DeterministicMockJudge`).
