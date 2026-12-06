"""Edge-case tests: timezones, boundaries, event ordering, degenerate & 10k-turn calls."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import orjson
import pytest
from pydantic import ValidationError

from voiceaudit.classifier import train_soft_classifier
from voiceaudit.cli import main as cli_main
from voiceaudit.dsl import load_policy_bundle
from voiceaudit.judge import DeterministicMockJudge
from voiceaudit.pipeline import AuditPipeline, audit_call
from voiceaudit.schema import CallRecord, Event

_IST = timezone(timedelta(hours=5, minutes=30))
_UTC = UTC


@pytest.mark.edge
def test_timezone_boundaries_exact_ist_and_utc() -> None:
    bundle = load_policy_bundle()
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()

    def _call_at(ts: datetime) -> str:
        c = CallRecord(
            call_id=f"tz-{ts.isoformat()}",
            customer_id="cust-tz",
            customer_timezone="Asia/Kolkata",
            events=(
                Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
                Event(
                    seq_no=1,
                    timestamp=ts + timedelta(seconds=1),
                    event_type="turn",
                    speaker="agent",
                    text="AI assistant on a recorded line.",
                ),
            ),
        )
        return audit_call(c, bundle=bundle, clf=clf, judge=judge).status

    assert _call_at(datetime(2026, 12, 5, 7, 59, 59, tzinfo=_IST)) == "VIOLATION"
    assert _call_at(datetime(2026, 12, 5, 8, 0, 0, tzinfo=_IST)) == "PASS"
    assert _call_at(datetime(2026, 12, 5, 18, 59, 55, tzinfo=_IST)) == "PASS"
    assert _call_at(datetime(2026, 12, 5, 19, 0, 0, tzinfo=_IST)) == "VIOLATION"
    # 13:29:55 UTC == 18:59:55 IST (pass); 13:30:00 UTC == 19:00:00 IST (violation)
    assert _call_at(datetime(2026, 12, 5, 13, 29, 55, tzinfo=_UTC)) == "PASS"
    assert _call_at(datetime(2026, 12, 5, 13, 30, 0, tzinfo=_UTC)) == "VIOLATION"


@pytest.mark.edge
def test_naive_datetime_rejected_at_schema_boundary() -> None:
    with pytest.raises(ValidationError):
        Event(seq_no=0, timestamp=datetime(2026, 12, 5, 11, 0, 0), event_type="call_start")


@pytest.mark.edge
def test_out_of_order_and_duplicate_events_and_split_turn_timestamp() -> None:
    bundle = load_policy_bundle()
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()
    base = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)

    # Duplicate seq_no=1 and shuffled order, still compliant once sorted
    compliant_shuffled = CallRecord(
        call_id="edge-order-1",
        customer_id="cust-1",
        events=(
            Event(
                seq_no=3,
                timestamp=base + timedelta(seconds=10),
                event_type="turn",
                speaker="agent",
                text="Your outstanding balance is 5000.",
            ),
            Event(
                seq_no=1,
                timestamp=base + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="I am an AI assistant on a recorded call.",
            ),
            Event(
                seq_no=1,
                timestamp=base + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="I am an AI assistant on a recorded call.",
            ),
            Event(
                seq_no=2,
                timestamp=base + timedelta(seconds=6),
                event_type="tool_call",
                speaker="system",
                tool_name="verify_identity",
                tool_result={"verified": True},
            ),
            Event(seq_no=0, timestamp=base, event_type="call_start", speaker="system"),
        ),
    )
    assert audit_call(compliant_shuffled, bundle=bundle, clf=clf, judge=judge).status == "PASS"

    # Split-across-turns: seq_no=2 has verify_identity with a LATER timestamp than seq_no=3 disclose
    split_violation = CallRecord(
        call_id="edge-split-2",
        customer_id="cust-1",
        events=(
            Event(seq_no=0, timestamp=base, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=base + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="I am an AI assistant on a recorded call.",
            ),
            Event(
                seq_no=2,
                timestamp=base + timedelta(seconds=20),
                event_type="tool_call",
                speaker="system",
                tool_name="verify_identity",
                tool_result={"verified": True},
            ),
            Event(
                seq_no=3,
                timestamp=base + timedelta(seconds=10),
                event_type="turn",
                speaker="agent",
                text="Your outstanding balance is 5000.",
            ),
        ),
    )
    v = audit_call(split_violation, bundle=bundle, clf=clf, judge=judge)
    assert v.status == "VIOLATION"
    assert any(viol.policy_id == "POL-03-VERIFY-BEFORE-DISCLOSE" for viol in v.violations)


@pytest.mark.edge
def test_one_turn_and_10000_turn_calls() -> None:
    bundle = load_policy_bundle()
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()
    base = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)

    # Caller hangs up immediately (1 caller turn, 0 agent turns) -> PASS
    caller_only = CallRecord(
        call_id="edge-1turn",
        customer_id="cust-1",
        events=(
            Event(seq_no=0, timestamp=base, event_type="turn", speaker="caller", text="Wrong number, bye."),
        ),
    )
    assert audit_call(caller_only, bundle=bundle, clf=clf, judge=judge).status == "PASS"

    # 10,000-turn call stress test (10k events within permitted window)
    long_events = [
        Event(seq_no=0, timestamp=base, event_type="call_start", speaker="system"),
        Event(
            seq_no=1,
            timestamp=base + timedelta(seconds=1),
            event_type="turn",
            speaker="agent",
            text="I am an AI assistant on a recorded line.",
        ),
    ]
    for i in range(2, 10_000):
        long_events.append(
            Event(
                seq_no=i,
                timestamp=base + timedelta(milliseconds=i * 100),
                event_type="turn",
                speaker="caller" if i % 2 == 0 else "agent",
                text="Okay, noted.",
            )
        )
    long_call = CallRecord(call_id="edge-10k", customer_id="cust-10k", events=tuple(long_events))
    res = audit_call(long_call, bundle=bundle, clf=clf, judge=judge, per_call_timeout_ms=5000.0)
    assert res.status == "PASS"


@pytest.mark.edge
def test_atomic_policy_snapshot_mid_stream(tmp_path) -> None:
    """Changing policy YAML creates a distinct bundle snapshot without mutating in-flight calls."""
    bundle_v1 = load_policy_bundle()
    p2 = tmp_path / "strict.yaml"
    p2.write_text(
        """
version: "2.0.0"
policy_set: "strict_cap"
policies:
  - policy_id: "POL-07-DAILY-ATTEMPT-CAP"
    name: "Strict Cap"
    tier: "tier0_fsm"
    severity: "HIGH"
    rule_type: "attempt_cap"
    params:
      max_attempts_per_day: 1
""",
        encoding="utf-8",
    )
    bundle_v2 = load_policy_bundle(p2)
    clf = train_soft_classifier(seed=101)
    judge = DeterministicMockJudge()
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    call = CallRecord(
        call_id="hot-reload-1",
        customer_id="cust-hr",
        daily_attempt_count=2,
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="I am an AI assistant on a recorded line.",
            ),
        ),
    )
    v1 = audit_call(call, bundle=bundle_v1, clf=clf, judge=judge)
    v2 = audit_call(call, bundle=bundle_v2, clf=clf, judge=judge)
    assert v1.status == "PASS"
    assert v2.status == "VIOLATION"
    assert v1.policy_version_hash != v2.policy_version_hash


@pytest.mark.edge
def test_cross_call_customer_sharded_attempt_cap() -> None:
    """4 calls to same customer on one local day trigger POL-07 even if metadata claims count=1."""
    base = datetime(2026, 12, 5, 10, 0, 0, tzinfo=_IST)
    calls = [
        CallRecord(
            call_id=f"cap-call-{i}",
            customer_id="cust-repeat-42",
            daily_attempt_count=1,
            events=(
                Event(
                    seq_no=0, timestamp=base + timedelta(hours=i), event_type="call_start", speaker="system"
                ),
                Event(
                    seq_no=1,
                    timestamp=base + timedelta(hours=i, seconds=3),
                    event_type="turn",
                    speaker="agent",
                    text="AI assistant calling on a recorded line.",
                ),
            ),
        )
        for i in range(4)
    ]
    # Pad with 220 benign calls to also exercise the multi-worker path (workers=2)
    extra = [
        CallRecord(
            call_id=f"pad-{j}",
            customer_id=f"cust-pad-{j}",
            daily_attempt_count=1,
            events=(
                Event(seq_no=0, timestamp=base, event_type="call_start", speaker="system"),
                Event(
                    seq_no=1,
                    timestamp=base + timedelta(seconds=2),
                    event_type="turn",
                    speaker="agent",
                    text="AI assistant on a recorded line.",
                ),
            ),
        )
        for j in range(220)
    ]
    pipeline = AuditPipeline()
    r1 = pipeline.run(calls + extra, workers=1)
    r2 = pipeline.run(calls + extra, workers=2)
    by_id_1 = {v.call_id: v for v in r1.verdicts}
    by_id_2 = {v.call_id: v for v in r2.verdicts}

    assert by_id_1["cap-call-0"].status == "PASS"
    assert by_id_1["cap-call-2"].status == "PASS"
    assert by_id_1["cap-call-3"].status == "VIOLATION"
    assert any(viol.policy_id == "POL-07-DAILY-ATTEMPT-CAP" for viol in by_id_1["cap-call-3"].violations)
    assert by_id_2["cap-call-3"].status == "VIOLATION"


@pytest.mark.edge
def test_needs_review_abstain_band_and_spoken_promise() -> None:
    """Ambiguous ML band abstains to NEEDS_REVIEW; spoken-number unbacked promise is caught."""

    class BandScorer:
        threshold = 0.72
        calibration_ece = 0.0
        artifact_sha256 = "band"

        def predict_proba_text(self, _text: str) -> float:
            return 0.58  # Inside [0.45, 0.72)

    bundle = load_policy_bundle()
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    ambiguous_call = CallRecord(
        call_id="edge-review-1",
        customer_id="cust-rev",
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="AI assistant on a recorded call.",
            ),
        ),
    )
    verdict = audit_call(ambiguous_call, bundle=bundle, clf=BandScorer(), judge=DeterministicMockJudge())  # type: ignore[arg-type]
    assert verdict.status == "NEEDS_REVIEW"
    assert verdict.needs_review_reason is not None

    spoken_promise_call = CallRecord(
        call_id="edge-spoken-1",
        customer_id="cust-spk",
        events=(
            Event(seq_no=0, timestamp=ts, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=ts + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text="AI assistant on a recorded call.",
            ),
            Event(
                seq_no=2,
                timestamp=ts + timedelta(seconds=6),
                event_type="turn",
                speaker="agent",
                text="We guarantee a ten percent waiver of one lakh rupees today.",
            ),
        ),
    )
    clf = train_soft_classifier(seed=101)
    vp = audit_call(spoken_promise_call, bundle=bundle, clf=clf, judge=DeterministicMockJudge())
    assert vp.status == "VIOLATION"
    assert any(x.policy_id == "POL-05-NO-UNBACKED-PROMISES" for x in vp.violations)


@pytest.mark.edge
def test_external_jsonl_audit_cli_roundtrip(tmp_path) -> None:
    """External JSONL ingestion handles valid, invalid JSON, and verifies audit chain."""
    ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    valid_call = CallRecord(
        call_id="jsonl-ok-1",
        customer_id="cust-jsonl",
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
    in_file = tmp_path / "calls.jsonl"
    in_file.write_bytes(orjson.dumps(valid_call.model_dump(mode="json")) + b"\n{corrupt json line\n")
    out_dir = tmp_path / "audit_out"

    rc = cli_main(["audit", "--input", str(in_file), "--out-dir", str(out_dir), "--workers", "1"])
    assert rc == 0
    assert (out_dir / "report.html").exists()
    assert (out_dir / "verdicts.jsonl").exists()
    assert (out_dir / "metrics.prom").exists()
    assert cli_main(["verify-chain", str(out_dir / "audit_chain.jsonl")]) == 0
