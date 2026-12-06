"""YAML policy-as-code loader and compiler into deterministic monitor specs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from voiceaudit.schema import Severity, Tier, canonical_hash


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Compiled, immutable single policy specification."""

    policy_id: str
    name: str
    tier: Tier
    severity: Severity
    rule_type: str
    params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PolicyBundle:
    """Atomic, version-hashed snapshot of all active policies."""

    version: str
    policy_set: str
    policy_version_hash: str
    policies: tuple[PolicySpec, ...]
    by_type: dict[str, tuple[PolicySpec, ...]]


def default_policy_path() -> Path:
    """Resolve the packaged default RBI/DPDP policy YAML file."""
    pkg_file = resources.files("voiceaudit.policies").joinpath("rbi_fair_practices.yaml")
    return Path(str(pkg_file))


def load_policy_bundle(path: str | Path | None = None) -> PolicyBundle:
    """Load, validate, and compile a YAML policy file into an immutable PolicyBundle."""
    target = Path(path) if path is not None else default_policy_path()
    raw_text = target.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict) or "policies" not in data:
        raise ValueError(f"Invalid policy YAML structure in {target}")

    version = str(data.get("version", "0.0.0"))
    policy_set = str(data.get("policy_set", "default"))
    compiled: list[PolicySpec] = []
    by_type: dict[str, list[PolicySpec]] = {}

    for item in data["policies"]:
        spec = PolicySpec(
            policy_id=str(item["policy_id"]),
            name=str(item["name"]),
            tier=item["tier"],
            severity=item["severity"],
            rule_type=str(item["rule_type"]),
            params=dict(item.get("params", {})),
        )
        compiled.append(spec)
        by_type.setdefault(spec.rule_type, []).append(spec)

    # Sort compiled policies deterministically by policy_id for reproducible execution
    compiled.sort(key=lambda p: p.policy_id)
    frozen_by_type = {k: tuple(sorted(v, key=lambda p: p.policy_id)) for k, v in sorted(by_type.items())}
    policy_hash = canonical_hash(data)

    return PolicyBundle(
        version=version,
        policy_set=policy_set,
        policy_version_hash=policy_hash,
        policies=tuple(compiled),
        by_type=frozen_by_type,
    )
