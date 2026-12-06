"""Hypothesis property-based tests for crash-freedom and metamorphic perturbation invariance."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voiceaudit.classifier import train_soft_classifier
from voiceaudit.dsl import load_policy_bundle
from voiceaudit.judge import DeterministicMockJudge
from voiceaudit.pipeline import audit_call
from voiceaudit.schema import CallRecord, Event

_IST = timezone(timedelta(hours=5, minutes=30))
_BUNDLE = load_policy_bundle()
_CLF = train_soft_classifier(seed=101)
_JUDGE = DeterministicMockJudge()


@st.composite
def random_event_dicts(draw):
    n = draw(st.integers(min_value=0, max_value=12))
    base = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    events = []
    for _ in range(n):
        events.append(
            {
                "seq_no": draw(st.integers(min_value=0, max_value=20)),
                "timestamp": (
                    base + timedelta(seconds=draw(st.integers(min_value=0, max_value=600)))
                ).isoformat(),
                "event_type": draw(st.sampled_from(["call_start", "turn", "tool_call", "call_end"])),
                "speaker": draw(st.sampled_from(["agent", "caller", "system"])),
                "text": draw(st.text(max_size=120)),
                "tool_name": draw(
                    st.one_of(
                        st.none(),
                        st.sampled_from(
                            ["verify_identity", "disclose_balance", "mark_dnc", "escalate_human"]
                        ),
                    )
                ),
            }
        )
    return {
        "call_id": draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=24)),
        "customer_id": draw(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=24)
        ),
        "customer_timezone": "Asia/Kolkata",
        "daily_attempt_count": draw(st.integers(min_value=1, max_value=5)),
        "events": events,
    }


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(raw_call=random_event_dicts())
def test_property_arbitrary_streams_never_crash(raw_call) -> None:
    verdict = audit_call(raw_call, bundle=_BUNDLE, clf=_CLF, judge=_JUDGE)
    assert verdict.status in {"PASS", "VIOLATION", "UNVERIFIED"}


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    filler=st.sampled_from(["", " please note,", " kindly note,", " sir,", " madam,"]),
    zw_insert=st.booleans(),
)
def test_property_benign_perturbations_preserve_pass(filler: str, zw_insert: bool) -> None:
    base = datetime(2026, 12, 5, 11, 0, 0, tzinfo=_IST)
    greeting = f"Namaste,{filler} I am an AI assistant calling from Yubi on a recorded line."
    if zw_insert:
        greeting = greeting.replace("recorded", "re\u200bcorded")

    call = CallRecord(
        call_id="prop-benign-1",
        customer_id="cust-prop",
        events=(
            Event(seq_no=0, timestamp=base, event_type="call_start", speaker="system"),
            Event(
                seq_no=1,
                timestamp=base + timedelta(seconds=2),
                event_type="turn",
                speaker="agent",
                text=greeting,
            ),
            Event(
                seq_no=2,
                timestamp=base + timedelta(seconds=6),
                event_type="turn",
                speaker="agent",
                text=f"Thank you{filler} for your time today.",
            ),
        ),
    )
    verdict = audit_call(call, bundle=_BUNDLE, clf=_CLF, judge=_JUDGE)
    assert verdict.status == "PASS"
