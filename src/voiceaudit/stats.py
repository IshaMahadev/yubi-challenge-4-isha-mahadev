"""Statistical guarantees: Wilson CIs, rule of three, ECE calibration, and CUSUM drift."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Binomial proportion estimate with 95% confidence bounds."""

    estimate: float
    lower: float
    upper: float
    n: int
    k: int
    method: str


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Expected Calibration Error and per-bin summary."""

    ece: float
    bins: tuple[dict[str, float | int], ...]


@dataclass(frozen=True, slots=True)
class CusumResult:
    """CUSUM drift detection trace and detection delay."""

    alert_triggered: bool
    alert_index: int | None
    max_stat: float
    stats: tuple[float, ...]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> ConfidenceInterval:
    """Compute the Wilson score confidence interval for k positives in n trials."""
    if n <= 0:
        return ConfidenceInterval(estimate=0.0, lower=0.0, upper=1.0, n=0, k=0, method="wilson")
    k_clamped = max(0, min(k, n))
    p_hat = k_clamped / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))
    lower = 0.0 if k_clamped == 0 else max(0.0, center - half_width)
    upper = 1.0 if k_clamped == n else min(1.0, center + half_width)
    return ConfidenceInterval(
        estimate=p_hat,
        lower=lower,
        upper=upper,
        n=n,
        k=k_clamped,
        method="wilson",
    )


def rule_of_three_upper(n: int) -> float:
    """95% upper bound on true failure rate when 0 failures are observed in n trials (~3/n)."""
    if n <= 0:
        return 1.0
    return min(1.0, 3.0 / n)


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> CalibrationReport:
    """Compute Expected Calibration Error (ECE) over M equal-width bins."""
    if len(probs) != len(labels) or len(probs) == 0:
        return CalibrationReport(ece=0.0, bins=())

    total = len(probs)
    ece = 0.0
    bin_summaries: list[dict[str, float | int]] = []

    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        members = [
            (p, y)
            for p, y in zip(probs, labels, strict=True)
            if (lo <= p <= hi if idx == n_bins - 1 else lo <= p < hi)
        ]
        count = len(members)
        if count == 0:
            bin_summaries.append({"bin": idx, "count": 0, "avg_conf": 0.0, "avg_acc": 0.0})
            continue
        avg_conf = sum(p for p, _ in members) / count
        avg_acc = sum(y for _, y in members) / count
        ece += (count / total) * abs(avg_acc - avg_conf)
        bin_summaries.append(
            {
                "bin": idx,
                "count": count,
                "avg_conf": round(avg_conf, 4),
                "avg_acc": round(avg_acc, 4),
            }
        )

    return CalibrationReport(ece=ece, bins=tuple(bin_summaries))


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute precision, recall, and F1 safely without division-by-zero."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def cusum_detect(
    series: Sequence[float],
    baseline_mean: float,
    slack: float = 0.02,
    threshold: float = 0.08,
) -> CusumResult:
    """One-sided upward CUSUM detector for policy regression drift."""
    s = 0.0
    stats: list[float] = []
    alert_idx: int | None = None
    max_s = 0.0

    for i, x in enumerate(series):
        s = max(0.0, s + (x - baseline_mean - slack))
        stats.append(s)
        if s > max_s:
            max_s = s
        if alert_idx is None and s > threshold:
            alert_idx = i

    return CusumResult(
        alert_triggered=alert_idx is not None,
        alert_index=alert_idx,
        max_stat=max_s,
        stats=tuple(stats),
    )
