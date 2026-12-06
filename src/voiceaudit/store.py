"""Idempotent, PII-safe SQLite (WAL) verdict store and tamper-evident audit hash chain."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson

from voiceaudit.normalize import redact_pii
from voiceaudit.schema import Verdict, canonical_json_bytes

_GENESIS_HASH = "0" * 64


class VerdictStore:
    """SQLite-backed verdict store with idempotent writes on (call_id, policy_version_hash)."""

    def __init__(self, db_path: str | Path, chain_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chain_path = Path(chain_path) if chain_path is not None else None
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS verdicts (
                call_id TEXT NOT NULL,
                policy_version_hash TEXT NOT NULL,
                customer_id_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                violations_json TEXT NOT NULL,
                audit_latency_ms REAL NOT NULL,
                tier_ml_score REAL,
                tier2_escalated INTEGER NOT NULL,
                tier2_sampled INTEGER NOT NULL,
                needs_review_reason TEXT,
                error_reason TEXT,
                PRIMARY KEY (call_id, policy_version_hash)
            );

            CREATE TABLE IF NOT EXISTS dlq (
                call_id TEXT NOT NULL,
                policy_version_hash TEXT NOT NULL,
                error_reason TEXT NOT NULL,
                redacted_payload TEXT NOT NULL,
                PRIMARY KEY (call_id, policy_version_hash)
            );

            CREATE TABLE IF NOT EXISTS chain_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_hash TEXT NOT NULL,
                seq INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO chain_state (id, last_hash, seq) VALUES (1, '0000000000000000000000000000000000000000000000000000000000000000', 0);
            """
        )
        self._conn.commit()

    def write_verdicts(self, verdicts: Iterable[Verdict]) -> int:
        """Persist verdicts idempotently and append newly inserted verdicts to audit chain."""
        verdict_list = list(verdicts)
        if not verdict_list:
            return 0

        existing_cur = self._conn.execute("SELECT call_id, policy_version_hash FROM verdicts")
        existing_keys = {(str(r[0]), str(r[1])) for r in existing_cur.fetchall()}

        rows = []
        dlq_rows = []
        new_verdicts: list[Verdict] = []

        for v in verdict_list:
            safe_violations = [
                {
                    "policy_id": viol.policy_id,
                    "tier": viol.tier,
                    "severity": viol.severity,
                    "evidence_span": redact_pii(viol.evidence_span),
                    "detail": redact_pii(viol.detail),
                    "seq_no": viol.seq_no,
                    "confidence": viol.confidence,
                }
                for viol in v.violations
            ]
            safe_error = redact_pii(v.error_reason) if v.error_reason else None
            safe_review = redact_pii(v.needs_review_reason) if v.needs_review_reason else None
            rows.append(
                (
                    v.call_id,
                    v.policy_version_hash,
                    v.customer_id_hash,
                    v.status,
                    v.input_hash,
                    orjson.dumps(safe_violations).decode("utf-8"),
                    v.audit_latency_ms,
                    v.tier_ml_score,
                    int(v.tier2_escalated),
                    int(v.tier2_sampled),
                    safe_review,
                    safe_error,
                )
            )
            if (v.call_id, v.policy_version_hash) not in existing_keys:
                existing_keys.add((v.call_id, v.policy_version_hash))
                new_verdicts.append(v)

            if v.status == "UNVERIFIED":
                dlq_rows.append(
                    (
                        v.call_id,
                        v.policy_version_hash,
                        safe_error or "unverified",
                        redact_pii(v.input_hash),
                    )
                )

        before = self._conn.total_changes
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO verdicts (
                    call_id, policy_version_hash, customer_id_hash, status,
                    input_hash, violations_json, audit_latency_ms, tier_ml_score,
                    tier2_escalated, tier2_sampled, needs_review_reason, error_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(call_id, policy_version_hash) DO NOTHING
                """,
                rows,
            )
            if dlq_rows:
                self._conn.executemany(
                    """
                    INSERT INTO dlq (call_id, policy_version_hash, error_reason, redacted_payload)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(call_id, policy_version_hash) DO NOTHING
                    """,
                    dlq_rows,
                )

            if self.chain_path is not None and new_verdicts:
                cur = self._conn.execute("SELECT last_hash, seq FROM chain_state WHERE id = 1")
                last_hash, seq = cur.fetchone()
                self.chain_path.parent.mkdir(parents=True, exist_ok=True)
                with self.chain_path.open("ab") as fh:
                    for nv in new_verdicts:
                        seq += 1
                        record_payload = {
                            "seq": seq,
                            "prev_hash": last_hash,
                            "call_id": nv.call_id,
                            "policy_version_hash": nv.policy_version_hash,
                            "input_hash": nv.input_hash,
                            "status": nv.status,
                            "customer_id_hash": nv.customer_id_hash,
                        }
                        entry_hash = hashlib.sha256(canonical_json_bytes(record_payload)).hexdigest()
                        record_payload["entry_hash"] = entry_hash
                        fh.write(orjson.dumps(record_payload) + b"\n")
                        last_hash = entry_hash
                self._conn.execute(
                    "UPDATE chain_state SET last_hash = ?, seq = ? WHERE id = 1",
                    (last_hash, seq),
                )

        return self._conn.total_changes - before

    def count_verdicts(self) -> dict[str, int]:
        """Return verdict counts grouped by status."""
        cur = self._conn.execute("SELECT status, COUNT(*) FROM verdicts GROUP BY status")
        counts = {"PASS": 0, "VIOLATION": 0, "NEEDS_REVIEW": 0, "UNVERIFIED": 0}
        for status, count in cur.fetchall():
            counts[str(status)] = int(count)
        return counts

    def count_dlq(self) -> int:
        """Return total dead-lettered records."""
        cur = self._conn.execute("SELECT COUNT(*) FROM dlq")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def fetch_all_verdicts(self) -> list[dict[str, Any]]:
        """Return all stored verdicts deterministically ordered by call_id."""
        cur = self._conn.execute(
            """
            SELECT call_id, policy_version_hash, customer_id_hash, status,
                   input_hash, violations_json, audit_latency_ms, tier_ml_score,
                   tier2_escalated, tier2_sampled, needs_review_reason, error_reason
            FROM verdicts
            ORDER BY call_id, policy_version_hash
            """
        )
        results: list[dict[str, Any]] = []
        for row in cur.fetchall():
            results.append(
                {
                    "call_id": row[0],
                    "policy_version_hash": row[1],
                    "customer_id_hash": row[2],
                    "status": row[3],
                    "input_hash": row[4],
                    "violations": orjson.loads(row[5]),
                    "audit_latency_ms": row[6],
                    "tier_ml_score": row[7],
                    "tier2_escalated": bool(row[8]),
                    "tier2_sampled": bool(row[9]),
                    "needs_review_reason": row[10],
                    "error_reason": row[11],
                }
            )
        return results

    def close(self) -> None:
        self._conn.close()


def verify_audit_chain(chain_path: str | Path) -> tuple[bool, int, str]:
    """Verify tamper-evident SHA-256 hash chain; returns (ok, entries_checked, error_msg)."""
    path = Path(chain_path)
    if not path.exists():
        return False, 0, f"Chain file not found: {path}"

    expected_prev = _GENESIS_HASH
    expected_seq = 0
    for line_no, raw_line in enumerate(path.read_bytes().splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            entry = orjson.loads(raw_line)
        except orjson.JSONDecodeError as exc:
            return False, expected_seq, f"Invalid JSON at line {line_no}: {exc}"

        expected_seq += 1
        if entry.get("seq") != expected_seq:
            return False, expected_seq - 1, f"Sequence mismatch at line {line_no}"
        if entry.get("prev_hash") != expected_prev:
            return False, expected_seq - 1, f"Broken prev_hash link at line {line_no}"

        claimed_hash = entry.get("entry_hash")
        check_payload = {k: v for k, v in entry.items() if k != "entry_hash"}
        actual_hash = hashlib.sha256(canonical_json_bytes(check_payload)).hexdigest()
        if claimed_hash != actual_hash:
            return False, expected_seq - 1, f"Hash mismatch at line {line_no}"
        expected_prev = actual_hash

    return True, expected_seq, "OK"
