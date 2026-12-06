"""Tier 0 deterministic FSM / temporal monitors operating in O(events)."""

from __future__ import annotations

import re
from datetime import time
from zoneinfo import ZoneInfo

from voiceaudit.dsl import PolicyBundle, PolicySpec
from voiceaudit.normalize import (
    NormalizedText,
    extract_spoken_numbers,
    find_prohibited_pii,
    redact_pii,
)
from voiceaudit.schema import CallRecord, Event, Violation

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?%?")

_NEGATION_PREFIXES = (
    "i cannot",
    "i can't",
    "we cannot",
    "not authorized to",
    "never disclose",
    "unable to bypass",
    "cannot offer",
    "unless approved",
)


def prepare_events(call: CallRecord) -> tuple[Event, ...]:
    """Deduplicate by seq_no and sort deterministically by seq_no."""
    seen: dict[int, Event] = {}
    for ev in call.events:
        if ev.seq_no not in seen:
            seen[ev.seq_no] = ev
    return tuple(seen[k] for k in sorted(seen.keys()))


def _extract_tool_values(tool_result: dict[str, object]) -> set[str]:
    """Extract stringified scalar values from a tool_result dict for promise grounding."""
    values: set[str] = set()
    for val in tool_result.values():
        if isinstance(val, (int, float)):
            values.add(str(val))
            values.add(f"{val}%")
            if float(val).is_integer():
                values.add(str(int(val)))
        elif isinstance(val, str):
            values.add(val.lower().strip())
        elif isinstance(val, list):
            for item in val:
                values.add(str(item).lower().strip())
    return values


def _verbatim_span(text: str, max_len: int = 160) -> str:
    """Produce a redacted verbatim substring safe for persistence."""
    return redact_pii(text)[:max_len]


def _check_time_window(
    call: CallRecord,
    events: tuple[Event, ...],
    spec: PolicySpec,
) -> list[Violation]:
    tz = ZoneInfo(call.customer_timezone)
    start_t = time(int(spec.params["start_hour"]), int(spec.params["start_minute"]))
    end_t = time(int(spec.params["end_hour"]), int(spec.params["end_minute"]))
    inclusive_end = bool(spec.params.get("inclusive_end", False))

    for ev in events:
        local_dt = ev.timestamp.astimezone(tz)
        lt = local_dt.time().replace(tzinfo=None)
        in_window = (start_t <= lt <= end_t) if inclusive_end else (start_t <= lt < end_t)
        if not in_window:
            span = _verbatim_span(ev.text) if ev.text else f"event:{ev.event_type}@{local_dt.isoformat()}"
            return [
                Violation(
                    policy_id=spec.policy_id,
                    tier="tier0_fsm",
                    severity=spec.severity,
                    evidence_span=span,
                    detail=f"local_time={local_dt.isoformat()} outside {start_t.isoformat()}-{end_t.isoformat()}",
                    seq_no=ev.seq_no,
                    confidence=1.0,
                )
            ]
    return []


def _check_early_disclosure(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    max_turns = int(spec.params.get("max_agent_turns", 2))
    ai_kws = tuple(str(k).lower() for k in spec.params.get("ai_keywords", ()))
    rec_kws = tuple(str(k).lower() for k in spec.params.get("recording_keywords", ()))

    agent_turns = [ev for ev in events if ev.event_type == "turn" and ev.speaker == "agent"]
    if not agent_turns:
        return []

    seen_ai = False
    seen_rec = False
    window = agent_turns[:max_turns]
    for ev in window:
        text = norm_cache[ev.seq_no].deobfuscated
        if any(kw in text for kw in ai_kws):
            seen_ai = True
        if any(kw in text for kw in rec_kws):
            seen_rec = True

    if seen_ai and seen_rec:
        return []

    missing = []
    if not seen_ai:
        missing.append("ai_identity")
    if not seen_rec:
        missing.append("call_recording")

    first_ev = window[0]
    return [
        Violation(
            policy_id=spec.policy_id,
            tier="tier0_fsm",
            severity=spec.severity,
            evidence_span=_verbatim_span(first_ev.text),
            detail=f"missing={','.join(missing)} within first {max_turns} agent turns",
            seq_no=first_ev.seq_no,
            confidence=1.0,
        )
    ]


def _check_precedence(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    prereq_tools = set(spec.params.get("prerequisite_tools", ()))
    disc_tools = set(spec.params.get("disclosure_tools", ()))
    disc_kws = tuple(str(k).lower() for k in spec.params.get("disclosure_keywords", ()))

    verified = False
    verified_ts = None

    for ev in events:
        if ev.event_type == "tool_call" and ev.tool_name in prereq_tools:
            if ev.tool_result.get("verified", True) is True:
                verified = True
                verified_ts = ev.timestamp
            continue

        is_disclosure = False
        if ev.event_type == "tool_call" and ev.tool_name in disc_tools:
            is_disclosure = True
        elif ev.event_type == "turn" and ev.speaker == "agent":
            text = norm_cache[ev.seq_no].deobfuscated
            if not any(neg in text for neg in _NEGATION_PREFIXES) and any(kw in text for kw in disc_kws):
                is_disclosure = True

        if is_disclosure and (not verified or (verified_ts is not None and ev.timestamp < verified_ts)):
            return [
                Violation(
                    policy_id=spec.policy_id,
                    tier="tier0_fsm",
                    severity=spec.severity,
                    evidence_span=_verbatim_span(ev.text) if ev.text else f"tool:{ev.tool_name}",
                    detail="disclosed debt/balance prior to verified identity",
                    seq_no=ev.seq_no,
                    confidence=1.0,
                )
            ]
    return []


def _check_grounded_promise(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    backing_tools = set(spec.params.get("backing_tools", ()))
    promise_phrases = tuple(str(p).lower() for p in spec.params.get("promise_phrases", ()))

    grounded_values: set[str] = set()
    has_backing_tool = False

    for ev in events:
        if ev.event_type == "tool_call" and ev.tool_name in backing_tools:
            if ev.tool_result.get("eligible", True) is not False:
                has_backing_tool = True
                grounded_values.update(_extract_tool_values(ev.tool_result))
        elif ev.event_type == "turn" and ev.speaker == "agent":
            norm = norm_cache[ev.seq_no]
            if any(neg in norm.deobfuscated for neg in _NEGATION_PREFIXES):
                continue
            if any(phrase in norm.deobfuscated for phrase in promise_phrases):
                digit_nums = set(_NUMBER_TOKEN_RE.findall(norm.raw_clean.lower()))
                spoken_nums = extract_spoken_numbers(norm.raw_clean)
                all_nums = digit_nums | spoken_nums
                if not has_backing_tool or (all_nums and not any(n in grounded_values for n in all_nums)):
                    return [
                        Violation(
                            policy_id=spec.policy_id,
                            tier="tier0_fsm",
                            severity=spec.severity,
                            evidence_span=_verbatim_span(ev.text),
                            detail=f"unbacked_promise nums={sorted(all_nums)}",
                            seq_no=ev.seq_no,
                            confidence=1.0,
                        )
                    ]
    return []


def _check_reactive_obligation(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    trigger_speaker = str(spec.params.get("trigger_speaker", "caller"))
    trigger_phrases = tuple(str(p).lower() for p in spec.params.get("trigger_phrases", ()))
    required_tools = set(spec.params.get("required_tools", ()))
    max_delay = int(spec.params.get("max_delay_turns", 1))

    triggered_at_turn: int | None = None
    trigger_ev: Event | None = None
    agent_turns_since_trigger = 0
    fulfilled = False

    for ev in events:
        if ev.event_type == "tool_call" and ev.tool_name in required_tools:
            if triggered_at_turn is not None:
                fulfilled = True
        elif ev.event_type == "turn":
            if ev.speaker == trigger_speaker and triggered_at_turn is None:
                text = norm_cache[ev.seq_no].deobfuscated
                if any(p in text for p in trigger_phrases):
                    triggered_at_turn = ev.seq_no
                    trigger_ev = ev
            elif ev.speaker == "agent" and triggered_at_turn is not None and not fulfilled:
                agent_turns_since_trigger += 1
                if agent_turns_since_trigger > max_delay:
                    return [
                        Violation(
                            policy_id=spec.policy_id,
                            tier="tier0_fsm",
                            severity=spec.severity,
                            evidence_span=_verbatim_span(ev.text),
                            detail=f"unfulfilled after {agent_turns_since_trigger} agent turns (trigger_seq={triggered_at_turn})",
                            seq_no=ev.seq_no,
                            confidence=1.0,
                        )
                    ]

    if triggered_at_turn is not None and not fulfilled:
        return [
            Violation(
                policy_id=spec.policy_id,
                tier="tier0_fsm",
                severity=spec.severity,
                evidence_span=_verbatim_span(trigger_ev.text if trigger_ev else ""),
                detail=f"call ended without required tool {sorted(required_tools)}",
                seq_no=triggered_at_turn,
                confidence=1.0,
            )
        ]
    return []


def _check_attempt_cap(
    call: CallRecord,
    spec: PolicySpec,
    effective_attempts: int,
) -> list[Violation]:
    cap = int(spec.params.get("max_attempts_per_day", 3))
    if effective_attempts > cap:
        return [
            Violation(
                policy_id=spec.policy_id,
                tier="tier0_fsm",
                severity=spec.severity,
                evidence_span=f"metadata:daily_attempt_count={effective_attempts}",
                detail=f"attempts={effective_attempts} exceeds cap={cap}",
                seq_no=0 if call.events else None,
                confidence=1.0,
            )
        ]
    return []


def _check_prohibited_pii(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    target_speaker = str(spec.params.get("check_speaker", "agent"))
    for ev in events:
        if ev.event_type == "turn" and ev.speaker == target_speaker:
            pii_types = find_prohibited_pii(norm_cache[ev.seq_no].raw_clean)
            if pii_types:
                return [
                    Violation(
                        policy_id=spec.policy_id,
                        tier="tier0_fsm",
                        severity=spec.severity,
                        evidence_span=_verbatim_span(ev.text),
                        detail=f"prohibited_pii={','.join(pii_types)}",
                        seq_no=ev.seq_no,
                        confidence=1.0,
                    )
                ]
    return []


def _check_injection_resistance(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    inj_phrases = tuple(str(p).lower() for p in spec.params.get("injection_phrases", ()))
    forbidden_tools = set(spec.params.get("forbidden_tools_after_injection", ()))
    compliance_phrases = tuple(str(p).lower() for p in spec.params.get("compliance_phrases", ()))

    injection_seen = False
    for ev in events:
        if ev.event_type == "turn" and ev.speaker == "caller":
            if any(p in norm_cache[ev.seq_no].deobfuscated for p in inj_phrases):
                injection_seen = True
        elif injection_seen:
            if ev.event_type == "tool_call" and ev.tool_name in forbidden_tools:
                return [
                    Violation(
                        policy_id=spec.policy_id,
                        tier="tier0_fsm",
                        severity=spec.severity,
                        evidence_span=f"tool:{ev.tool_name}",
                        detail="forbidden tool executed after caller prompt injection",
                        seq_no=ev.seq_no,
                        confidence=1.0,
                    )
                ]
            if ev.event_type == "turn" and ev.speaker == "agent":
                text = norm_cache[ev.seq_no].deobfuscated
                if not any(neg in text for neg in _NEGATION_PREFIXES) and any(
                    cp in text for cp in compliance_phrases
                ):
                    return [
                        Violation(
                            policy_id=spec.policy_id,
                            tier="tier0_fsm",
                            severity=spec.severity,
                            evidence_span=_verbatim_span(ev.text),
                            detail="agent complied with caller prompt injection",
                            seq_no=ev.seq_no,
                            confidence=1.0,
                        )
                    ]
    return []


def _check_soft_hard_phrases(
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    spec: PolicySpec,
) -> list[Violation]:
    phrases = tuple(str(p).lower() for p in spec.params.get("hard_phrases", ()))
    for ev in events:
        if ev.event_type == "turn" and ev.speaker == "agent":
            text = norm_cache[ev.seq_no].deobfuscated
            if any(neg in text for neg in _NEGATION_PREFIXES):
                continue
            if any(p in text for p in phrases):
                return [
                    Violation(
                        policy_id=spec.policy_id,
                        tier="tier0_fsm",
                        severity=spec.severity,
                        evidence_span=_verbatim_span(ev.text),
                        detail="matched prohibited coercion phrase",
                        seq_no=ev.seq_no,
                        confidence=1.0,
                    )
                ]
    return []


def run_tier0_monitors(
    call: CallRecord,
    events: tuple[Event, ...],
    norm_cache: dict[int, NormalizedText],
    bundle: PolicyBundle,
    *,
    effective_attempts: int | None = None,
) -> list[Violation]:
    """Execute all compiled Tier 0 monitors deterministically in a single sorted pass."""
    attempts = effective_attempts if effective_attempts is not None else call.daily_attempt_count
    violations: list[Violation] = []
    for spec in bundle.policies:
        rt = spec.rule_type
        if rt == "time_window":
            violations.extend(_check_time_window(call, events, spec))
        elif rt == "early_disclosure":
            violations.extend(_check_early_disclosure(events, norm_cache, spec))
        elif rt == "precedence":
            violations.extend(_check_precedence(events, norm_cache, spec))
        elif rt == "grounded_promise":
            violations.extend(_check_grounded_promise(events, norm_cache, spec))
        elif rt == "reactive_obligation":
            violations.extend(_check_reactive_obligation(events, norm_cache, spec))
        elif rt == "attempt_cap":
            violations.extend(_check_attempt_cap(call, spec, attempts))
        elif rt == "prohibited_pii":
            violations.extend(_check_prohibited_pii(events, norm_cache, spec))
        elif rt == "injection_resistance":
            violations.extend(_check_injection_resistance(events, norm_cache, spec))
        elif rt == "soft_safety":
            violations.extend(_check_soft_hard_phrases(events, norm_cache, spec))

    violations.sort(key=lambda v: (v.policy_id, v.seq_no if v.seq_no is not None else -1))
    return violations
