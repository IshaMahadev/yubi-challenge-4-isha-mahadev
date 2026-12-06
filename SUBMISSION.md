**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Isha Mahadev

**Institution & Roll Identifier:** [Vellore Institute of Technology, Bhopal | 23BCE10163]

**GitHub Repository Link:** [https://github.com/IshaMahadev/yubi-challenge-4-isha-mahadev]

**Target Commit Hash:** `a4eecc1102ff8f31fd3707b71178847b0d204454` (code freeze; `submission-v1`)

## 1. Problem Definition
Autonomous lending, KYC, and collections voice agents at 100,000 calls/day (~1.2 calls/s, 10x bursts) face RBI Fair Practices and DPDP constraints: calling windows, AI/recording disclosure, KYC-before-disclosure, harassment bans, grounded promises, DNC/distress escalation, attempt caps, PII masking, and prompt-injection resistance. The auditor must be more trustworthy than the agent: deterministic on hard rules, statistically bounded on fuzzy rules, and fail-closed.

## 2. Solution Approach with Use Case
1. **Policy-as-Code:** Rules live in `src/voiceaudit/policies/rbi_fair_practices.yaml`, hashed atomically (`9d93cb60992aecaa`).
2. **Ingest & Partitioning:** Calls validate via Pydantic v2 (`run` or `voiceaudit audit --input calls.jsonl`); malformed/empty streams fail-closed to the DLQ (`UNVERIFIED`). Valid calls shard by `CRC32(customer_id)` in chronological order for lock-free stateful attempt caps (`POL-07`).
3. **Three-Tier Cascade:** Tier 0 FSMs verify temporal/state invariants in $O(n)$; Tier 1 loads a SHA-256-verified JSON scorer (`1354d02e4f465e68`); Tier 2 routes uncertain (`[0.45, 0.72)`) and CRC32-sampled calls to a pluggable judge, emitting `NEEDS_REVIEW` when abstaining.
4. **Persistence & Reporting:** Redacted verdicts persist idempotently to SQLite WAL (`PRIMARY KEY (call_id, policy_version_hash)`) and append to a tamper-evident `audit_chain.jsonl` (`verify-chain`), generating `report.html` and `metrics.prom`.

**Trade-Offs:** Rules-first + calibrated ML + sampled/abstain judge over full-LLM auditing (cost/determinism); fail-closed `UNVERIFIED`/`NEEDS_REVIEW` over fail-open; idempotent SQLite + hash chain over 2PC; Python + SHA-verified pure-Python scorer over Rust.

## 3. User Interface Design
CLI (`make run` / `voiceaudit audit`) prints policy/model hashes, verdict breakdown, 95% Wilson CIs, latency quantiles, ECE, chain status, and CUSUM drift, and writes offline Jinja2 `report.html`.

## 4. System Architecture & Technical Approach
Each call is deduplicated and sorted by `seq_no`. Tier 0 compiles single-pass FSMs (`ZoneInfo` boundaries, KYC precedence, reactive obligations, bounded non-backtracking regexes). Normalization (`normalize.py`) performs NFKC, zero-width stripping, homoglyph/leet folding, Indian spoken-number parsing (`"one lakh"`, `"ten percent"`), and Verhoeff Aadhaar checksum validation (preventing false positives on 12-digit reference IDs). Tier 1 pairs word `(1,2)` and char_wb `(3,5)` TF-IDF with Platt-calibrated `LogisticRegression` (`ECE=0.0051`). Pre-trained weights serialize as SHA-256-verified JSON (`FastTextScorer`), eliminating `sklearn` imports in workers.

## 5. Invariants, Concurrency & Edge Conditions
`tests/invariants/` (31 tests total; `ruff` + `mypy --strict` clean) proves 9 invariants:
1. **Conservation:** `PASS + VIOLATION + NEEDS_REVIEW + DLQ == ingested`.
2. **Determinism:** Byte-identical verdicts across runs and 1 vs. 4 workers.
3. **Idempotency:** Replay leaves SQLite and `audit_chain.jsonl` unchanged.
4. **Fail-Closed:** Crashes, timeouts, empty/corrupt inputs emit `UNVERIFIED`.
5. **Monotonicity:** Injecting a violation never preserves `PASS`.
6. **PII Safety:** Verhoeff Aadhaar/PAN/account/phone redacted across DB, chain, HTML.
7. **Latency Bound:** p99 `< 15 ms` (`1.2–2.9 ms` observed).
8. **Audit Chain:** `verify_audit_chain` detects single-byte tampering.
9. **Verbatim Evidence & Precedence:** Turn spans match redacted transcripts verbatim; `ML=0` never clears Tier 0.

## 6. Empirical Benchmarks & Performance Metrics
Inside pinned `python:3.12-slim` Docker (`--network none`, Linux x86_64, 8 vCPUs, `seed=42`, 100,000 held-out synthetic calls, 10% violations, 5% adversarial, 0.5% malformed):

| Workers | Wall Time | Throughput | p50 / p95 / p99 (ms) |
|---|---|---|---|
| 1 | 72.05s | 1,387.9 calls/s | 0.612 / 0.906 / 1.136 |
| 4 | 43.28s | 2,310.3 calls/s | 0.929 / 1.539 / 2.198 |
| 8 | 28.73s | 3,480.1 calls/s | 1.082 / 1.819 / 3.386 |

- **10x Burst (10k):** `2.94s` (`3,404.7 calls/s`). **CUSUM Drift:** `0`-call delay (`batch 10`).
- **100k Accuracy:** Tier 0 rules `P=1.00, R=1.00`; Tier 1+2 `POL-04` on unseen phrasing `P=1.00, R=0.885, F1=0.939` (`ECE=0.0051`). `PASS=89,603`, `VIOLATION=9,906`, `UNVERIFIED=491` (`9.95%`, CI `[9.77%, 10.14%]`).
- **Realistic (4%, n=4,000):** `4.17%` `[3.60%, 4.84%]`. **Clean (0%, n=2,000):** `0` FPs (`rule-of-three <= 0.0015`). *Limit:* synthetic templates differ from live ASR.

## 7. Trade-Off Analysis & Scalability Limits
Customer-partitioned `FastTextScorer` achieves `3,356 calls/s` with zero lock contention. At 10x scale (1M calls/day), bottlenecks shift to: (1) Python multiprocessing IPC $\to$ Kafka customer-keyed partitions + Rust/PyO3 workers; (2) single-writer SQLite $\to$ partitioned Postgres/ClickHouse; (3) Tier 2 LLM spend $\to$ uncertainty cascade + response caching.

## 8. AI Assistance Audit Log
**Tools:** Antigravity (Gemini) for scaffolding, test design, and optimization.
**Real Bugs Caught & Fixed:**
1. *Evidence/seq_no mismatch:* `_check_reactive_obligation` initially logged the caller's trigger span alongside the offending agent turn's `seq_no`, caught by `test_invariant_9_verbatim_evidence_and_tier0_precedence`; fixed by aligning span and `seq_no` to the offending agent turn.
2. *IEEE-754 Wilson CI underflow:* `wilson_ci(0, 100)` returned `3.47e-18` instead of `0.0`; fixed with exact boundary clamping.
3. *Spurious TF-IDF correlation:* Neutral `"You should still pay today"` scored `0.898` due to training skew; fixed by balancing neutral payment phrasing in training data.
