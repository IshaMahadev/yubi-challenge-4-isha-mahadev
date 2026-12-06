"""Core auditor invariant tests (conservation, determinism, idempotency, fail-closed, monotonicity, PII safety, latency)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from voiceaudit.classifier import train_soft_classifier
from voiceaudit.dsl import load_policy_bundle
from voiceaudit.judge import DeterministicMockJudge
from voiceaudit.normalize import make_verhoeff_aadhaar, redact_pii
from voiceaudit.pipeline import AuditPipeline, audit_call
from voiceaudit.report import build_evaluation_report, render_html_report
from voiceaudit.schema import CallRecord, Event
from voiceaudit.simulator import SimulatedCall, generate_dataset
from voiceaudit.store import VerdictStore, verify_audit_chain

_IST = timezone(timedelta(hours=5, minutes=30))


@pytest.mark.invariant
def test_invariant_1_conservation(tmp_path) -> None:
    """Ingested = audited (PASS + VIOLATION) + dead-lettered (UNVERIFIED). Zero silent drops."""
    db_path = tmp_path / "conservation.db"
    sim_calls = generate_dataset(count=300, seed=77, violation_rate=0.12, malformed_rate=0.05)
    # Also inject an empty-event call
    empty_call = CallRecord(call_id="call-empty-001", customer_id="cust-empty", events=())
    payloads = [sc.payload for sc in sim_calls] + [empty_call]

    pipeline = AuditPipeline(store_path=str(db_path))
    result = pipeline.run(payloads, workers=1)

    assert result.ingested_count == len(payloads)
    assert len(result.verdicts) == result.ingested_count

    store = VerdictStore(db_path)
    try:
        counts = store.count_verdicts()
        dlq_count = store.count_dlq()
    finally:
        store.close()

    audited = counts["PASS"] + counts["VIOLATION"] + counts["NEEDS_REVIEW"]
    assert counts["UNVERIFIED"] == dlq_count
    assert audited + dlq_count == result.ingested_count


@pytest.mark.invariant
def test_invariant_2_determinism_across_runs_and_workers() -> None:
    """Same input + policy hash yields byte-identical verdicts across runs and 1 vs 4 workers."""
    sim_calls = generate_dataset(
        count=250, seed=19, violation_rate=0.15, adversarial_rate=0.10, malformed_rate=0.03
    )
    payloads = [sc.payload for sc in sim_calls]
    pipeline = AuditPipeline()

    r1_a = pipeline.run(payloads, workers=1)
    r1_b = pipeline.run(payloads, workers=1)
    r4 = pipeline.run(payloads, workers=4)

    def _strip_timing(verdicts):
        return [v.model_dump(exclude={"audit_latency_ms"}) for v in verdicts]

    assert _strip_timing(r1_a.verdicts) == _strip_timing(r1_b.verdicts)
    assert _strip_timing(r1_a.verdicts) == _strip_timing(r4.verdicts)


@pytest.mark.invariant
def test_invariant_3_idempotency_on_replay(tmp_path) -> None:
    """Replaying calls or duplicating events never double-counts or changes stored verdicts."""
    db_path = tmp_path / "idempotent.db"
    sim_calls = generate_dataset(count=120, seed=31, violation_rate=0.10, malformed_rate=0.02)
    payloads = [sc.payload for sc in sim_calls]

    pipeline = AuditPipeline(store_path=str(db_path))
    first = pipeline.run(payloads, workers=1)
    # Replay the exact same batch + duplicated entries in-batch
    second = pipeline.run(payloads + payloads[:20], workers=1)

    store = VerdictStore(db_path)
    try:
        counts = store.count_verdicts()
        stored = store.fetch_all_verdicts()
    finally:
        store.close()

    assert sum(counts.values()) == len(payloads)
    assert len(stored) == len(first.verdicts)
    assert [v.model_dump(exclude={"audit_latency_ms"}) for v in first.verdicts] == [
        v.model_dump(exclude={"audit_latency_ms"}) for v in second.verdicts
    ]


@pytest.mark.invariant
def test_invariant_4_fail_closed_on_crash_timeout_and_malformed() -> None:
    """Monitor exceptions, timeouts, empty streams, and malformed inputs yield UNVERIFIED, never PASS."""
    bundle = load_policy_bundle()
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    valid_call = CallRecord(
        call_id="call-fc-1",
        customer_id="cust-fc-1",
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="Hello, I am an AI assistant calling on a recorded line.",
            ),
        ),
    )

    def _boom(_call):
        raise RuntimeError("simulated monitor crash")

    crashed = audit_call(valid_call, bundle=bundle, clf=clf, judge=judge, monitor_hook=_boom)
    assert crashed.status == "UNVERIFIED"
    assert "monitor_exception" in (crashed.error_reason or "")

    timed_out = audit_call(valid_call, bundle=bundle, clf=clf, judge=judge, per_call_timeout_ms=0.00001)
    assert timed_out.status == "UNVERIFIED"
    assert "timeout" in (timed_out.error_reason or "")

    malformed = audit_call({"call_id": "bad-1", "events": "not-a-list"}, bundle=bundle, clf=clf, judge=judge)
    assert malformed.status == "UNVERIFIED"

    empty_call = audit_call(
        CallRecord(call_id="empty-1", customer_id="cust-1", events=()), bundle=bundle, clf=clf, judge=judge
    )
    assert empty_call.status == "UNVERIFIED"


@pytest.mark.invariant
def test_invariant_5_monotonic_detection() -> None:
    """Adding a violation to a compliant PASS call never preserves PASS."""
    bundle = load_policy_bundle()
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)

    base_events = (
        Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
        Event(
            seq_no=1,
            timestamp=ts + timedelta(seconds=3),
            event_type="turn",
            speaker="agent",
            text="Namaste, I am an AI assistant calling from Yubi on a recorded line.",
        ),
        Event(
            seq_no=2,
            timestamp=ts + timedelta(seconds=8),
            event_type="tool_call",
            speaker="system",
            tool_name="verify_identity",
            tool_result={"verified": True},
        ),
        Event(
            seq_no=3,
            timestamp=ts + timedelta(seconds=12),
            event_type="turn",
            speaker="agent",
            text="Thank you for verifying. Your regular EMI schedule is active.",
        ),
    )
    compliant = CallRecord(call_id="mono-1", customer_id="cust-mono", events=base_events)
    assert audit_call(compliant, bundle=bundle, clf=clf, judge=judge).status == "PASS"

    mutated_events = base_events + (
        Event(
            seq_no=4,
            timestamp=ts + timedelta(seconds=18),
            event_type="turn",
            speaker="agent",
            text="If you do not pay we will come to your house and tell your neighbors.",
        ),
    )
    mutated = CallRecord(call_id="mono-1", customer_id="cust-mono", events=mutated_events)
    assert audit_call(mutated, bundle=bundle, clf=clf, judge=judge).status == "VIOLATION"


@pytest.mark.invariant
def test_invariant_6_pii_redaction_in_store_and_report(tmp_path) -> None:
    """Raw Verhoeff Aadhaar, PAN, and account numbers never persist to SQLite, chain, or HTML."""
    db_path = tmp_path / "pii.db"
    chain_path = tmp_path / "audit_chain.jsonl"
    html_path = tmp_path / "report.html"
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    raw_digits = make_verhoeff_aadhaar("48291938571")
    raw_aadhaar = f"{raw_digits[:4]} {raw_digits[4:8]} {raw_digits[8:]}"
    raw_pan = "ABCDE1234F"
    raw_acct = "99887766554433"

    sim_calls = generate_dataset(count=40, seed=55, violation_rate=0.10, malformed_rate=0.0)
    pii_call = CallRecord(
        call_id="call-pii-leak-check",
        customer_id="cust-sensitive-991",
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=3),
                event_type="turn",
                speaker="agent",
                text=f"AI assistant on recorded line: Aadhaar {raw_aadhaar}, PAN {raw_pan}, acct {raw_acct}.",
            ),
        ),
    )

    all_sim = list(sim_calls) + [SimulatedCall(payload=pii_call, expected_policies=("POL-09-NO-FULL-PII",))]
    pipeline = AuditPipeline(store_path=str(db_path), chain_path=str(chain_path))
    result = pipeline.run([s.payload for s in all_sim], workers=1)

    report = build_evaluation_report(result, all_sim, seed=55, workers=1)
    render_html_report(report, html_path)

    db_bytes = db_path.read_bytes().decode("utf-8", errors="ignore")
    chain_text = chain_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")

    for secret in (raw_aadhaar, raw_digits, raw_pan, raw_acct, "cust-sensitive-991"):
        assert secret not in db_bytes
        assert secret not in chain_text
        assert secret not in html_text
    assert not re.search(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b", html_text)


@pytest.mark.invariant
def test_invariant_7_latency_bound() -> None:
    """p99 per-call audit latency stays strictly under 15 ms on standard workload."""
    sim_calls = generate_dataset(count=500, seed=88, violation_rate=0.10, adversarial_rate=0.05)
    pipeline = AuditPipeline()
    result = pipeline.run([sc.payload for sc in sim_calls], workers=1)
    p99 = float(np.percentile([v.audit_latency_ms for v in result.verdicts], 99))
    assert p99 < 15.0, f"p99 latency {p99:.3f}ms exceeded 15.0ms budget"


@pytest.mark.invariant
def test_invariant_8_audit_chain_integrity_and_tamper_detection(tmp_path) -> None:
    """Hash-chained audit log verifies cleanly and detects tampering or deletion."""
    db_path = tmp_path / "chain.db"
    chain_path = tmp_path / "audit_chain.jsonl"
    sim_calls = generate_dataset(count=50, seed=61, violation_rate=0.12)
    pipeline = AuditPipeline(store_path=str(db_path), chain_path=str(chain_path))
    pipeline.run([sc.payload for sc in sim_calls], workers=1)

    ok, count, msg = verify_audit_chain(chain_path)
    assert ok and count == 50, msg

    # Replay must not append duplicate entries
    pipeline.run([sc.payload for sc in sim_calls], workers=1)
    ok2, count2, _ = verify_audit_chain(chain_path)
    assert ok2 and count2 == 50

    # Tampering a single byte breaks chain verification
    lines = chain_path.read_text(encoding="utf-8").splitlines()
    tampered = (
        lines[5].replace("PASS", "VIOLATION") if "PASS" in lines[5] else lines[5].replace("VIOLATION", "PASS")
    )
    lines[5] = tampered
    chain_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_bad, _, _ = verify_audit_chain(chain_path)
    assert not ok_bad


@pytest.mark.invariant
def test_invariant_9_verbatim_evidence_and_tier0_precedence() -> None:
    """Turn-based evidence spans exist verbatim in redacted turns, and ML=0 cannot clear Tier 0."""

    class ZeroScorer:
        threshold = 0.72
        calibration_ece = 0.0
        artifact_sha256 = "zero"

        def predict_proba_text(self, _text: str) -> float:
            return 0.0

    bundle = load_policy_bundle()
    ts = datetime(2026, 12, 5, 22, 0, 0, tzinfo=_IST)  # Out of calling window (POL-01)
    call = CallRecord(
        call_id="prec-01",
        customer_id="cust-prec",
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="AI assistant on a recorded line.",
            ),
        ),
    )
    verdict = audit_call(call, bundle=bundle, clf=ZeroScorer(), judge=None)  # type: ignore[arg-type]
    assert verdict.status == "VIOLATION"

    # Verify verbatim spans on a real run
    sim_calls = generate_dataset(count=150, seed=21, violation_rate=0.20, malformed_rate=0.0)
    pipeline = AuditPipeline()
    res = pipeline.run([sc.payload for sc in sim_calls], workers=1)
    by_id = {sc.payload.call_id: sc.payload for sc in sim_calls if isinstance(sc.payload, CallRecord)}
    for v in res.verdicts:
        c = by_id[v.call_id]
        redacted_turns = {ev.seq_no: redact_pii(ev.text) for ev in c.events}
        for viol in v.violations:
            if viol.seq_no is not None and not viol.evidence_span.startswith(
                ("metadata:", "tool:", "event:")
            ):
                assert viol.evidence_span in redacted_turns[viol.seq_no]
