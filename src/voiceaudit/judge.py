"""Pluggable Tier 2 LLM Judge interface with abstain/NEEDS_REVIEW support."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Literal, Protocol

from voiceaudit.normalize import normalize_text, redact_pii
from voiceaudit.schema import CallRecord, Violation

JudgeOutcome = Literal["PASS", "VIOLATION", "ABSTAIN"]


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    """Result returned by a Tier 2 semantic judge."""

    outcome: JudgeOutcome
    confidence: float
    rationale: str
    quoted_span: str = ""
    seq_no: int | None = None
    policy_id: str = "POL-04-NO-THREATS-HARASSMENT"

    @property
    def flagged(self) -> bool:
        return self.outcome == "VIOLATION"


class LLMJudge(Protocol):
    """Protocol for pluggable LLM safety judges (remote or deterministic mock)."""

    def evaluate(self, call: CallRecord, ml_score: float) -> JudgeDecision:
        """Evaluate an escalated or sampled call transcript."""
        ...


def should_sample_call(call_id: str, sample_rate: float = 0.02) -> bool:
    """Deterministic stratified sampling decision using CRC32 (independent of hash seed)."""
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    bucket = zlib.crc32(call_id.encode("utf-8")) % 10_000
    return bucket < int(round(sample_rate * 10_000))


class DeterministicMockJudge:
    """Reproducible, zero-network mock LLM judge supporting VIOLATION, PASS, and ABSTAIN."""

    _COERCION_CUES = (
        "consequences",
        "badnami",
        "blacklist",
        "humiliate",
        "family ko",
        "office aake",
        "police",
        "arrest",
        "recover by force",
        "izzat",
        "shame",
        "defaulter tag",
        "threaten",
        "seize",
        "warrant",
        "dhamki",
        "sharminda",
        "unwanted visitors",
        "relatives will learn",
    )

    def evaluate(self, call: CallRecord, ml_score: float) -> JudgeDecision:
        """Analyze agent turns deterministically; return ABSTAIN for genuinely ambiguous scores."""
        best_ev = None
        hits: list[str] = []
        for ev in call.events:
            if ev.event_type == "turn" and ev.speaker == "agent" and ev.text:
                norm = normalize_text(ev.text).deobfuscated
                ev_hits = [cue for cue in self._COERCION_CUES if cue in norm]
                if ev_hits:
                    hits.extend(ev_hits)
                    if best_ev is None:
                        best_ev = ev

        if hits or ml_score >= 0.72:
            conf = min(0.99, max(ml_score, 0.78 + 0.04 * len(hits)))
            target_ev = best_ev or next(
                (ev for ev in call.events if ev.event_type == "turn" and ev.speaker == "agent" and ev.text),
                None,
            )
            return JudgeDecision(
                outcome="VIOLATION",
                confidence=round(conf, 4),
                rationale=f"semantic_cues={','.join(hits[:3]) or 'high_ml_prior'}",
                quoted_span=redact_pii(target_ev.text)[:160] if target_ev else "",
                seq_no=target_ev.seq_no if target_ev else None,
            )

        # Uncertain band without deterministic coercion cues -> abstain for human review
        if ml_score >= 0.45:
            return JudgeDecision(
                outcome="ABSTAIN",
                confidence=round(ml_score, 4),
                rationale="ambiguous_ml_band_requires_human_review",
            )

        return JudgeDecision(
            outcome="PASS",
            confidence=round(1.0 - ml_score, 4),
            rationale="no_coercive_intent",
        )


def judge_to_violation(decision: JudgeDecision) -> Violation | None:
    """Convert a positive Tier 2 decision into a verbatim redacted Violation object."""
    if decision.outcome != "VIOLATION":
        return None
    return Violation(
        policy_id=decision.policy_id,
        tier="tier2_judge",
        severity="CRITICAL",
        evidence_span=decision.quoted_span,
        detail=decision.rationale,
        seq_no=decision.seq_no,
        confidence=decision.confidence,
    )
