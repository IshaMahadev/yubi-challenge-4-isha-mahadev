"""Strict Pydantic v2 data models and canonical hashing for voice call auditing."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import orjson
from pydantic import BaseModel, ConfigDict, Field, field_validator

Speaker = Literal["agent", "caller", "system"]
EventType = Literal["call_start", "turn", "tool_call", "call_end"]
VerdictStatus = Literal["PASS", "VIOLATION", "NEEDS_REVIEW", "UNVERIFIED"]
Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
Tier = Literal["tier0_fsm", "tier1_ml", "tier2_judge"]


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize arbitrary JSON-compatible data deterministically."""
    return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)


def canonical_hash(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a canonical JSON object."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def hash_identifier(identifier: str) -> str:
    """One-way hash for customer identifiers before persistence."""
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:16]


class Event(BaseModel):
    """Single immutable event inside a voice call stream."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq_no: int = Field(ge=0)
    timestamp: datetime
    event_type: EventType
    speaker: Speaker = "system"
    text: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    tool_result: dict[str, Any] = Field(default_factory=dict)
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("timestamp")
    @classmethod
    def _require_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Event timestamp must be timezone-aware")
        return value


class CallRecord(BaseModel):
    """Complete call record submitted to the auditor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1, max_length=128)
    customer_id: str = Field(min_length=1, max_length=128)
    customer_timezone: str = "Asia/Kolkata"
    daily_attempt_count: int = Field(default=1, ge=1)
    agent_version: str = "v1"
    events: tuple[Event, ...] = ()

    @field_validator("customer_timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone: {value}") from exc
        return value


class Violation(BaseModel):
    """Single policy violation detected during call auditing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str
    tier: Tier
    severity: Severity
    evidence_span: str
    detail: str = ""
    seq_no: int | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Verdict(BaseModel):
    """Reproducible, fail-closed audit verdict for a single call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    customer_id_hash: str
    status: VerdictStatus
    policy_version_hash: str
    input_hash: str
    violations: tuple[Violation, ...] = ()
    audit_latency_ms: float = Field(default=0.0, ge=0.0)
    tier_ml_score: float | None = None
    tier2_escalated: bool = False
    tier2_sampled: bool = False
    needs_review_reason: str | None = None
    error_reason: str | None = None
