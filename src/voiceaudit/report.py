"""Metrics aggregation, Prometheus export, CLI formatting, and standalone HTML reporting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from voiceaudit.pipeline import PipelineResult
from voiceaudit.simulator import SimulatedCall
from voiceaudit.stats import cusum_detect, precision_recall_f1, rule_of_three_upper, wilson_ci


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregated audit metrics, confidence bounds, and per-policy breakdown."""

    summary: dict[str, float | int | str | bool]
    policy_rows: tuple[dict[str, float | int | str], ...]


def build_evaluation_report(
    result: PipelineResult,
    sim_calls: Sequence[SimulatedCall] | None = None,
    *,
    seed: int = 0,
    workers: int = 1,
    batch_size_cusum: int = 250,
    chain_ok: bool = True,
) -> EvaluationReport:
    """Aggregate verdicts (with ground-truth P/R/F1 if simulator labels are supplied)."""
    verdict_by_id = {v.call_id: v for v in result.verdicts}
    latencies = [v.audit_latency_ms for v in result.verdicts] or [0.0]

    pass_count = sum(1 for v in result.verdicts if v.status == "PASS")
    violation_count = sum(1 for v in result.verdicts if v.status == "VIOLATION")
    review_count = sum(1 for v in result.verdicts if v.status == "NEEDS_REVIEW")
    unverified_count = sum(1 for v in result.verdicts if v.status == "UNVERIFIED")
    tier2_esc = sum(1 for v in result.verdicts if v.tier2_escalated)
    tier2_samp = sum(1 for v in result.verdicts if v.tier2_sampled)

    audited_valid = pass_count + violation_count + review_count
    ci = wilson_ci(violation_count, max(1, audited_valid))

    all_policies = sorted(
        ({p for sc in sim_calls for p in sc.expected_policies} if sim_calls else set())
        | {viol.policy_id for v in result.verdicts for viol in v.violations}
    )

    policy_rows: list[dict[str, float | int | str]] = []
    for pol in all_policies:
        flagged = sum(1 for v in result.verdicts if any(viol.policy_id == pol for viol in v.violations))
        zero_bound = f"<= {rule_of_three_upper(max(1, audited_valid)):.5f}" if flagged == 0 else "N/A"
        if sim_calls is None:
            policy_rows.append(
                {
                    "policy_id": pol,
                    "flagged_count": flagged,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "precision": -1.0,
                    "recall": -1.0,
                    "f1": -1.0,
                    "zero_bound": zero_bound,
                }
            )
            continue

        tp = fp = fn = 0
        for sc in sim_calls:
            if sc.is_malformed:
                continue
            cid = sc.payload.call_id if hasattr(sc.payload, "call_id") else sc.payload["call_id"]
            v = verdict_by_id.get(cid)
            if v is None:
                continue
            pred_set = {viol.policy_id for viol in v.violations}
            exp_set = set(sc.expected_policies)
            in_pred = pol in pred_set
            in_exp = pol in exp_set
            if in_pred and in_exp:
                tp += 1
            elif in_pred and not in_exp:
                fp += 1
            elif not in_pred and in_exp:
                fn += 1

        prf = precision_recall_f1(tp, fp, fn)
        policy_rows.append(
            {
                "policy_id": pol,
                "flagged_count": flagged,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prf["precision"],
                "recall": prf["recall"],
                "f1": prf["f1"],
                "zero_bound": zero_bound,
            }
        )

    rates: list[float] = []
    for i in range(0, len(result.verdicts), batch_size_cusum):
        chunk = result.verdicts[i : i + batch_size_cusum]
        if chunk:
            rates.append(sum(1 for v in chunk if v.status == "VIOLATION") / len(chunk))
    baseline = rates[0] if rates else 0.10
    cusum = cusum_detect(rates, baseline_mean=baseline, slack=0.03, threshold=0.10)

    summary: dict[str, float | int | str | bool] = {
        "policy_version_hash": result.policy_version_hash,
        "model_sha256": result.model_sha256,
        "seed": seed,
        "workers": workers,
        "ingested_count": result.ingested_count,
        "total_verdicts": len(result.verdicts),
        "pass_count": pass_count,
        "violation_count": violation_count,
        "needs_review_count": review_count,
        "unverified_count": unverified_count,
        "violation_rate": ci.estimate,
        "ci_lower": ci.lower,
        "ci_upper": ci.upper,
        "wall_time_sec": result.wall_time_sec,
        "throughput_calls_per_sec": result.throughput_calls_per_sec,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "calibration_ece": result.calibration_ece,
        "tier2_escalated": tier2_esc,
        "tier2_sampled": tier2_samp,
        "cusum_alert": cusum.alert_triggered,
        "cusum_alert_batch": cusum.alert_index if cusum.alert_index is not None else -1,
        "cusum_max_stat": cusum.max_stat,
        "chain_ok": chain_ok,
        "has_ground_truth": sim_calls is not None,
    }
    return EvaluationReport(summary=summary, policy_rows=tuple(policy_rows))


def render_html_report(report: EvaluationReport, out_path: str | Path) -> Path:
    """Render standalone HTML report via Jinja2."""
    template_dir = Path(str(resources.files("voiceaudit").joinpath("templates")))
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html")
    html = template.render(summary=report.summary, policy_rows=report.policy_rows)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def write_prometheus_metrics(report: EvaluationReport, out_path: str | Path) -> Path:
    """Write Prometheus text exposition metrics for production observability."""
    s = report.summary
    lines = [
        "# HELP voiceaudit_calls_total Total calls processed by verdict status",
        "# TYPE voiceaudit_calls_total counter",
        f'voiceaudit_calls_total{{status="PASS"}} {s["pass_count"]}',
        f'voiceaudit_calls_total{{status="VIOLATION"}} {s["violation_count"]}',
        f'voiceaudit_calls_total{{status="NEEDS_REVIEW"}} {s["needs_review_count"]}',
        f'voiceaudit_calls_total{{status="UNVERIFIED"}} {s["unverified_count"]}',
        "# HELP voiceaudit_latency_ms Audit latency quantiles in milliseconds",
        "# TYPE voiceaudit_latency_ms gauge",
        f'voiceaudit_latency_ms{{quantile="0.5"}} {float(s["p50_ms"]):.4f}',
        f'voiceaudit_latency_ms{{quantile="0.95"}} {float(s["p95_ms"]):.4f}',
        f'voiceaudit_latency_ms{{quantile="0.99"}} {float(s["p99_ms"]):.4f}',
        "# HELP voiceaudit_throughput_calls_per_sec Pipeline throughput",
        "# TYPE voiceaudit_throughput_calls_per_sec gauge",
        f"voiceaudit_throughput_calls_per_sec {float(s['throughput_calls_per_sec']):.2f}",
    ]
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def format_cli_summary(report: EvaluationReport) -> str:
    """Format a concise terminal summary of audit metrics."""
    s = report.summary
    lines = [
        "=== VoiceAudit Execution Summary ===",
        f"Policy Hash   : {str(s['policy_version_hash'])[:16]} | Model SHA: {str(s['model_sha256'])[:16] or 'inline'}",
        f"Calls Audited : {s['total_verdicts']} (ingested={s['ingested_count']}, workers={s['workers']})",
        f"Verdicts      : PASS={s['pass_count']} | VIOLATION={s['violation_count']} | NEEDS_REVIEW={s['needs_review_count']} | UNVERIFIED(DLQ)={s['unverified_count']}",
        f"Violation Rate: {float(s['violation_rate']) * 100:.2f}% (95% Wilson CI: [{float(s['ci_lower']) * 100:.2f}%, {float(s['ci_upper']) * 100:.2f}%])",
        f"Throughput    : {float(s['throughput_calls_per_sec']):.1f} calls/s (wall={float(s['wall_time_sec']):.2f}s)",
        f"Latency (ms)  : p50={float(s['p50_ms']):.3f} | p95={float(s['p95_ms']):.3f} | p99={float(s['p99_ms']):.3f}",
        f"Calibrated ECE: {float(s['calibration_ece']):.4f} | Tier2 Esc/Samp={s['tier2_escalated']}/{s['tier2_sampled']} | Chain OK={s['chain_ok']}",
        f"CUSUM Drift   : alert={s['cusum_alert']} (max_stat={float(s['cusum_max_stat']):.4f})",
        "",
        "Per-Policy Breakdown:",
    ]
    for row in report.policy_rows:
        if s["has_ground_truth"]:
            lines.append(
                f"  {row['policy_id']:<35} flagged={row['flagged_count']:<5} "
                f"P={float(row['precision']):.4f} R={float(row['recall']):.4f} F1={float(row['f1']):.4f}"
            )
        else:
            lines.append(f"  {row['policy_id']:<35} flagged={row['flagged_count']:<5}")
    return "\n".join(lines)
