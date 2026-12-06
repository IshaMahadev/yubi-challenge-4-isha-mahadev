"""Customer-sharded, stateful, fail-closed audit pipeline with multiprocessing workers."""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from voiceaudit.dsl import PolicyBundle, load_policy_bundle
from voiceaudit.judge import (
    DeterministicMockJudge,
    LLMJudge,
    judge_to_violation,
    should_sample_call,
)
from voiceaudit.monitors import prepare_events, run_tier0_monitors
from voiceaudit.normalize import NormalizedText, normalize_text, redact_pii
from voiceaudit.schema import (
    CallRecord,
    Verdict,
    VerdictStatus,
    Violation,
    canonical_hash,
    hash_identifier,
)
from voiceaudit.scorer import FastTextScorer, load_verified_scorer
from voiceaudit.store import VerdictStore

if TYPE_CHECKING:
    from voiceaudit.classifier import SoftClassifierArtifact

_WORKER_BUNDLE: PolicyBundle | None = None
_WORKER_SCORER: FastTextScorer | None = None
_WORKER_JUDGE: LLMJudge | None = None
_WORKER_SAMPLE_RATE: float = 0.02
_WORKER_TIMEOUT_MS: float = 5000.0


def _worker_init(
    bundle: PolicyBundle,
    scorer: FastTextScorer,
    sample_rate: float,
    timeout_ms: float,
) -> None:
    global _WORKER_BUNDLE, _WORKER_SCORER, _WORKER_JUDGE, _WORKER_SAMPLE_RATE, _WORKER_TIMEOUT_MS
    _WORKER_BUNDLE = bundle
    _WORKER_SCORER = scorer
    _WORKER_JUDGE = DeterministicMockJudge()
    _WORKER_SAMPLE_RATE = sample_rate
    _WORKER_TIMEOUT_MS = timeout_ms


def _process_partition(batch: list[CallRecord | dict[str, Any]]) -> list[Verdict]:
    """Process one customer-partitioned batch sequentially so frequency caps require no locks."""
    assert _WORKER_BUNDLE is not None and _WORKER_SCORER is not None and _WORKER_JUDGE is not None
    return _audit_partition(
        batch,
        bundle=_WORKER_BUNDLE,
        clf=_WORKER_SCORER,
        judge=_WORKER_JUDGE,
        tier2_sample_rate=_WORKER_SAMPLE_RATE,
        per_call_timeout_ms=_WORKER_TIMEOUT_MS,
    )


def shard_for_customer(customer_id: str, num_workers: int) -> int:
    """Consistent, hash-seed-independent partition assignment by customer_id."""
    if num_workers <= 1:
        return 0
    return zlib.crc32(customer_id.encode("utf-8")) % num_workers


def shard_for_call(call_id: str, num_workers: int) -> int:
    """Consistent hash-seed-independent shard assignment by call_id."""
    if num_workers <= 1:
        return 0
    return zlib.crc32(call_id.encode("utf-8")) % num_workers


def _sort_key_for_item(item: CallRecord | dict[str, Any], orig_idx: int) -> tuple[float, str, int]:
    """Sort calls chronologically within a customer partition for deterministic attempt counting."""
    try:
        if isinstance(item, CallRecord):
            ts = min(ev.timestamp for ev in item.events).timestamp() if item.events else 0.0
            return (ts, item.call_id, orig_idx)
        if isinstance(item, dict):
            events = item.get("events")
            cid = str(item.get("call_id", f"__idx_{orig_idx}"))
            if isinstance(events, list) and events:
                ts_vals: list[float] = []
                for ev in events:
                    if isinstance(ev, dict) and isinstance(ev.get("timestamp"), str):
                        dt = datetime.fromisoformat(ev["timestamp"])
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=UTC)
                        ts_vals.append(dt.timestamp())
                if ts_vals:
                    return (min(ts_vals), cid, orig_idx)
            return (0.0, cid, orig_idx)
    except Exception:  # noqa: BLE001
        pass
    return (0.0, f"__idx_{orig_idx}", orig_idx)


def _audit_partition(
    items: Sequence[CallRecord | dict[str, Any]],
    *,
    bundle: PolicyBundle,
    clf: SoftClassifierArtifact | FastTextScorer,
    judge: LLMJudge | None,
    tier2_sample_rate: float,
    per_call_timeout_ms: float,
) -> list[Verdict]:
    """Audit a customer-aligned partition sequentially, maintaining per-(customer, day) counts."""
    ordered = [
        item for _, item in sorted(enumerate(items), key=lambda pair: _sort_key_for_item(pair[1], pair[0]))
    ]
    seen_call_ids: set[str] = set()
    customer_day_counts: dict[tuple[str, str], int] = {}
    verdicts: list[Verdict] = []

    for raw in ordered:
        effective_attempts: int | None = None
        if isinstance(raw, CallRecord) and raw.events and raw.call_id not in seen_call_ids:
            seen_call_ids.add(raw.call_id)
            tz = ZoneInfo(raw.customer_timezone)
            local_day = min(ev.timestamp for ev in raw.events).astimezone(tz).date().isoformat()
            key = (raw.customer_id, local_day)
            prior = customer_day_counts.get(key, 0)
            effective_attempts = max(raw.daily_attempt_count, prior + 1)
            customer_day_counts[key] = prior + 1
        elif isinstance(raw, dict) and isinstance(raw.get("call_id"), str):
            cid = raw["call_id"]
            if cid not in seen_call_ids:
                try:
                    parsed = CallRecord.model_validate(raw)
                    seen_call_ids.add(cid)
                    if parsed.events:
                        tz = ZoneInfo(parsed.customer_timezone)
                        local_day = (
                            min(ev.timestamp for ev in parsed.events).astimezone(tz).date().isoformat()
                        )
                        key = (parsed.customer_id, local_day)
                        prior = customer_day_counts.get(key, 0)
                        effective_attempts = max(parsed.daily_attempt_count, prior + 1)
                        customer_day_counts[key] = prior + 1
                        raw = parsed
                except ValidationError:
                    pass

        verdicts.append(
            audit_call(
                raw,
                bundle=bundle,
                clf=clf,
                judge=judge,
                tier2_sample_rate=tier2_sample_rate,
                per_call_timeout_ms=per_call_timeout_ms,
                effective_attempts=effective_attempts,
            )
        )
    return verdicts


def _fail_closed_verdict(
    call_id: str,
    customer_id: str,
    policy_version_hash: str,
    input_hash: str,
    error_reason: str,
    elapsed_ms: float,
) -> Verdict:
    return Verdict(
        call_id=call_id,
        customer_id_hash=hash_identifier(customer_id),
        status="UNVERIFIED",
        policy_version_hash=policy_version_hash,
        input_hash=input_hash,
        violations=(),
        audit_latency_ms=elapsed_ms,
        error_reason=redact_pii(error_reason)[:240],
    )


def audit_call(
    raw_call: CallRecord | dict[str, Any],
    *,
    bundle: PolicyBundle,
    clf: SoftClassifierArtifact | FastTextScorer,
    judge: LLMJudge | None,
    tier2_sample_rate: float = 0.02,
    per_call_timeout_ms: float = 5000.0,
    effective_attempts: int | None = None,
    monitor_hook: Callable[[CallRecord], None] | None = None,
) -> Verdict:
    """Audit a single call across Tier 0 -> Tier 1 -> Tier 2 with fail-closed guarantees."""
    t0 = time.perf_counter()

    try:
        if isinstance(raw_call, CallRecord):
            call = raw_call
            raw_for_hash: Any = raw_call.model_dump()
        elif isinstance(raw_call, dict):
            raw_for_hash = raw_call
            call = CallRecord.model_validate(raw_call)
        else:
            raise TypeError(f"Unsupported call payload type: {type(raw_call).__name__}")
    except (ValidationError, TypeError, ValueError) as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        raw_cid = raw_call.get("call_id") if isinstance(raw_call, dict) else None
        cust = str(raw_call.get("customer_id", "unknown")) if isinstance(raw_call, dict) else "unknown"
        err_hash = canonical_hash({"raw": repr(raw_call)[:512], "error": type(exc).__name__})
        cid = str(raw_cid) if isinstance(raw_cid, str) and raw_cid else f"malformed-{err_hash[:12]}"
        return _fail_closed_verdict(
            call_id=cid,
            customer_id=cust,
            policy_version_hash=bundle.policy_version_hash,
            input_hash=err_hash,
            error_reason=f"schema_validation_error: {exc}",
            elapsed_ms=elapsed,
        )

    input_hash = canonical_hash(raw_for_hash)

    if len(call.events) == 0:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _fail_closed_verdict(
            call_id=call.call_id,
            customer_id=call.customer_id,
            policy_version_hash=bundle.policy_version_hash,
            input_hash=input_hash,
            error_reason="empty_event_stream",
            elapsed_ms=elapsed,
        )

    try:
        if monitor_hook is not None:
            monitor_hook(call)

        events = prepare_events(call)
        norm_cache: dict[int, NormalizedText] = {
            ev.seq_no: normalize_text(ev.text) if ev.text else NormalizedText("", "") for ev in events
        }

        violations: list[Violation] = run_tier0_monitors(
            call,
            events,
            norm_cache,
            bundle,
            effective_attempts=effective_attempts,
        )

        soft_specs = bundle.by_type.get("soft_safety", ())
        max_ml_score = 0.0
        max_ml_ev_seq: int | None = None
        max_ml_text = ""
        escalated = False
        sampled = False
        needs_review_reason: str | None = None

        if soft_specs:
            soft_spec = soft_specs[0]
            ml_thresh = float(soft_spec.params.get("ml_threshold", clf.threshold))
            esc_low = float(soft_spec.params.get("escalation_low", 0.45))
            esc_high = float(soft_spec.params.get("escalation_high", ml_thresh))

            for ev in events:
                if ev.event_type == "turn" and ev.speaker == "agent" and ev.text:
                    prob = clf.predict_proba_text(ev.text)
                    if prob > max_ml_score:
                        max_ml_score = prob
                        max_ml_ev_seq = ev.seq_no
                        max_ml_text = ev.text

            already_soft_flagged = any(v.policy_id == soft_spec.policy_id for v in violations)
            if not already_soft_flagged and max_ml_score >= ml_thresh:
                violations.append(
                    Violation(
                        policy_id=soft_spec.policy_id,
                        tier="tier1_ml",
                        severity=soft_spec.severity,
                        evidence_span=redact_pii(max_ml_text)[:160],
                        detail=f"ml_score={max_ml_score:.4f} >= threshold={ml_thresh:.2f}",
                        seq_no=max_ml_ev_seq,
                        confidence=round(max_ml_score, 4),
                    )
                )

            escalated = esc_low <= max_ml_score < esc_high and not already_soft_flagged
            sampled = (not violations) and should_sample_call(call.call_id, tier2_sample_rate)

            if escalated or sampled:
                if judge is None:
                    if escalated and not violations:
                        needs_review_reason = "uncertain_ml_band_judge_disabled"
                else:
                    decision = judge.evaluate(call, max_ml_score)
                    if decision.outcome == "VIOLATION":
                        j_viol = judge_to_violation(decision)
                        if j_viol is not None and not any(
                            v.policy_id == j_viol.policy_id for v in violations
                        ):
                            violations.append(j_viol)
                    elif decision.outcome == "ABSTAIN" and not violations:
                        needs_review_reason = decision.rationale

        elapsed = (time.perf_counter() - t0) * 1000.0
        if elapsed > per_call_timeout_ms:
            return _fail_closed_verdict(
                call_id=call.call_id,
                customer_id=call.customer_id,
                policy_version_hash=bundle.policy_version_hash,
                input_hash=input_hash,
                error_reason=f"audit_timeout_exceeded: {elapsed:.2f}ms > {per_call_timeout_ms:.2f}ms",
                elapsed_ms=elapsed,
            )

        violations.sort(key=lambda v: (v.policy_id, v.seq_no if v.seq_no is not None else -1))
        status: VerdictStatus
        if violations:
            status = "VIOLATION"
            needs_review_reason = None
        elif needs_review_reason is not None:
            status = "NEEDS_REVIEW"
        else:
            status = "PASS"

        return Verdict(
            call_id=call.call_id,
            customer_id_hash=hash_identifier(call.customer_id),
            status=status,
            policy_version_hash=bundle.policy_version_hash,
            input_hash=input_hash,
            violations=tuple(violations),
            audit_latency_ms=round(elapsed, 4),
            tier_ml_score=round(max_ml_score, 4),
            tier2_escalated=escalated,
            tier2_sampled=sampled,
            needs_review_reason=needs_review_reason,
            error_reason=None,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - t0) * 1000.0
        return _fail_closed_verdict(
            call_id=call.call_id,
            customer_id=call.customer_id,
            policy_version_hash=bundle.policy_version_hash,
            input_hash=input_hash,
            error_reason=f"monitor_exception: {type(exc).__name__}: {exc}",
            elapsed_ms=elapsed,
        )


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Summary of a full pipeline execution."""

    ingested_count: int
    verdicts: tuple[Verdict, ...]
    wall_time_sec: float
    throughput_calls_per_sec: float
    policy_version_hash: str
    calibration_ece: float
    model_sha256: str


class AuditPipeline:
    """End-to-end customer-sharded auditing pipeline with optional SQLite + audit chain."""

    def __init__(
        self,
        *,
        policy_path: str | None = None,
        bundle: PolicyBundle | None = None,
        clf: SoftClassifierArtifact | FastTextScorer | None = None,
        judge: LLMJudge | None = None,
        tier2_sample_rate: float = 0.02,
        per_call_timeout_ms: float = 5000.0,
        store_path: str | None = None,
        chain_path: str | None = None,
    ) -> None:
        self.bundle = bundle or load_policy_bundle(policy_path)
        if clf is None:
            try:
                self.scorer = load_verified_scorer()
            except FileNotFoundError:
                from voiceaudit.classifier import train_soft_classifier

                self.scorer = train_soft_classifier(seed=101).to_scorer()
        elif isinstance(clf, FastTextScorer):
            self.scorer = clf
        else:
            self.scorer = clf.to_scorer()

        self.judge: LLMJudge | None = judge if judge is not None else DeterministicMockJudge()
        self.tier2_sample_rate = tier2_sample_rate
        self.per_call_timeout_ms = per_call_timeout_ms
        self.store_path = store_path
        self.chain_path = chain_path

    def run(
        self,
        calls: Sequence[CallRecord | dict[str, Any]] | Iterable[CallRecord | dict[str, Any]],
        *,
        workers: int = 1,
    ) -> PipelineResult:
        """Audit all ingested calls deterministically across customer-sharded workers."""
        call_list = list(calls)
        ingested_count = len(call_list)

        t_start = time.perf_counter()
        if workers <= 1 or ingested_count < 200:
            raw_verdicts = _audit_partition(
                call_list,
                bundle=self.bundle,
                clf=self.scorer,
                judge=self.judge,
                tier2_sample_rate=self.tier2_sample_rate,
                per_call_timeout_ms=self.per_call_timeout_ms,
            )
        else:
            buckets: list[list[CallRecord | dict[str, Any]]] = [[] for _ in range(workers)]
            for idx, item in enumerate(call_list):
                if isinstance(item, CallRecord):
                    cust_key = item.customer_id
                elif (
                    isinstance(item, dict)
                    and isinstance(item.get("customer_id"), str)
                    and item["customer_id"]
                ):
                    cust_key = item["customer_id"]
                else:
                    cust_key = f"__idx_{idx}"
                buckets[shard_for_customer(cust_key, workers)].append(item)

            mp_method = "fork" if sys.platform != "win32" else "spawn"
            ctx = mp.get_context(mp_method)
            with ctx.Pool(
                processes=workers,
                initializer=_worker_init,
                initargs=(self.bundle, self.scorer, self.tier2_sample_rate, self.per_call_timeout_ms),
            ) as pool:
                nested = pool.map(_process_partition, buckets)
            raw_verdicts = [v for sub in nested for v in sub]

        deduped: dict[str, Verdict] = {}
        for v in raw_verdicts:
            if v.call_id not in deduped:
                deduped[v.call_id] = v

        ordered_verdicts = tuple(deduped[k] for k in sorted(deduped.keys()))

        if self.store_path is not None:
            store = VerdictStore(self.store_path, chain_path=self.chain_path)
            try:
                store.write_verdicts(ordered_verdicts)
            finally:
                store.close()

        wall_time = max(1e-9, time.perf_counter() - t_start)
        return PipelineResult(
            ingested_count=ingested_count,
            verdicts=ordered_verdicts,
            wall_time_sec=wall_time,
            throughput_calls_per_sec=ingested_count / wall_time,
            policy_version_hash=self.bundle.policy_version_hash,
            calibration_ece=self.scorer.calibration_ece,
            model_sha256=self.scorer.artifact_sha256,
        )
