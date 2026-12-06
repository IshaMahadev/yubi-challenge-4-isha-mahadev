"""Command-line interface for VoiceAudit (`run`, `audit`, `bench`, `train`, `verify-chain`)."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import orjson

from voiceaudit.classifier import train_soft_classifier
from voiceaudit.pipeline import AuditPipeline
from voiceaudit.report import (
    build_evaluation_report,
    format_cli_summary,
    render_html_report,
    write_prometheus_metrics,
)
from voiceaudit.simulator import generate_dataset
from voiceaudit.stats import cusum_detect, rule_of_three_upper
from voiceaudit.store import verify_audit_chain


def _cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "verdicts.db"
    chain_path = out_dir / "audit_chain.jsonl"
    for p in (db_path, chain_path):
        if p.exists():
            p.unlink()

    sim_calls = generate_dataset(
        count=args.count,
        seed=args.seed,
        violation_rate=args.violation_rate,
        adversarial_rate=args.adversarial_rate,
        malformed_rate=args.malformed_rate,
    )
    pipeline = AuditPipeline(store_path=str(db_path), chain_path=str(chain_path))
    result = pipeline.run([sc.payload for sc in sim_calls], workers=args.workers)
    chain_ok, _, _ = verify_audit_chain(chain_path)
    report = build_evaluation_report(
        result,
        sim_calls,
        seed=args.seed,
        workers=args.workers,
        chain_ok=chain_ok,
    )

    html_path = render_html_report(report, out_dir / "report.html")
    prom_path = write_prometheus_metrics(report, out_dir / "metrics.prom")
    json_path = out_dir / "metrics.json"
    json_path.write_bytes(
        orjson.dumps({"summary": report.summary, "policies": report.policy_rows}, option=orjson.OPT_INDENT_2)
    )

    print(format_cli_summary(report))
    print(f"\nArtifacts written: {html_path}, {db_path}, {chain_path}, {prom_path}, {json_path}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "verdicts.db"
    chain_path = out_dir / "audit_chain.jsonl"
    for p in (db_path, chain_path):
        if p.exists():
            p.unlink()

    payloads: list[dict[str, Any]] = []
    for line_no, raw_bytes in enumerate(in_path.read_bytes().splitlines(), start=1):
        if not raw_bytes.strip():
            continue
        try:
            obj = orjson.loads(raw_bytes)
            if not isinstance(obj, dict):
                raise ValueError("JSONL line must be an object")
            payloads.append(obj)
        except Exception as exc:  # noqa: BLE001
            payloads.append(
                {"call_id": f"bad-line-{line_no}", "customer_id": "unknown", "events": f"parse_error:{exc}"}
            )

    pipeline = AuditPipeline(store_path=str(db_path), chain_path=str(chain_path))
    result = pipeline.run(payloads, workers=args.workers)
    chain_ok, _, _ = verify_audit_chain(chain_path)
    report = build_evaluation_report(result, None, seed=0, workers=args.workers, chain_ok=chain_ok)

    html_path = render_html_report(report, out_dir / "report.html")
    prom_path = write_prometheus_metrics(report, out_dir / "metrics.prom")
    verdicts_jsonl = out_dir / "verdicts.jsonl"
    with verdicts_jsonl.open("wb") as fh:
        for v in result.verdicts:
            fh.write(orjson.dumps(v.model_dump(mode="json")) + b"\n")

    print(format_cli_summary(report))
    print(f"\nArtifacts written: {html_path}, {verdicts_jsonl}, {db_path}, {chain_path}, {prom_path}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    clf = train_soft_classifier(seed=args.seed)
    sp, mp = clf.to_scorer().save_verified(args.out_dir)
    print(
        f"Trained & verified scorer saved: {sp}, {mp} (ECE={clf.calibration_ece:.5f}, threshold={clf.threshold:.4f})"
    )
    return 0


def _cmd_verify_chain(args: argparse.Namespace) -> int:
    ok, count, msg = verify_audit_chain(args.chain_path)
    if ok:
        print(f"Audit chain VERIFIED: {count} entries checked.")
        return 0
    print(f"Audit chain FAILED at entry {count}: {msg}", file=sys.stderr)
    return 1


def _cmd_bench(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Environment: Python {platform.python_version()} | OS={platform.system()} {platform.machine()} "
        f"| CPU_count={os.cpu_count()} | Seed={args.seed}",
        flush=True,
    )
    sim_calls = generate_dataset(
        count=args.count,
        seed=args.seed,
        violation_rate=0.10,
        adversarial_rate=0.05,
        malformed_rate=0.005,
    )
    payloads = [sc.payload for sc in sim_calls]
    pipeline = AuditPipeline()

    max_w = min(args.max_workers, os.cpu_count() or 4)
    worker_configs = sorted({1, min(4, max_w), max_w})
    bench_rows = []
    last_result = None

    for w in worker_configs:
        res = pipeline.run(payloads, workers=w)
        last_result = res
        rep = build_evaluation_report(res, sim_calls, seed=args.seed, workers=w)
        bench_rows.append(
            {
                "workers": w,
                "count": args.count,
                "wall_time_sec": round(res.wall_time_sec, 3),
                "throughput_calls_per_sec": round(res.throughput_calls_per_sec, 1),
                "p50_ms": round(float(rep.summary["p50_ms"]), 3),
                "p95_ms": round(float(rep.summary["p95_ms"]), 3),
                "p99_ms": round(float(rep.summary["p99_ms"]), 3),
            }
        )
        print(
            f"[Bench workers={w}] wall={res.wall_time_sec:.2f}s | "
            f"throughput={res.throughput_calls_per_sec:.1f} calls/s | "
            f"p50={rep.summary['p50_ms']:.3f}ms p95={rep.summary['p95_ms']:.3f}ms p99={rep.summary['p99_ms']:.3f}ms",
            flush=True,
        )

    burst_calls = generate_dataset(count=10_000, seed=args.seed + 7, violation_rate=0.10)
    t0 = time.perf_counter()
    burst_res = pipeline.run([sc.payload for sc in burst_calls], workers=max_w)
    burst_sec = time.perf_counter() - t0
    print(
        f"[10x Burst 10k calls] wall={burst_sec:.2f}s | throughput={burst_res.throughput_calls_per_sec:.1f} calls/s",
        flush=True,
    )

    drift_calls = generate_dataset(
        count=4000,
        seed=args.seed + 99,
        violation_rate=0.08,
        regression_at=2000,
        regression_rate=0.25,
    )
    drift_res = pipeline.run([sc.payload for sc in drift_calls], workers=max_w)
    batch_size = 200
    rates = [
        sum(1 for v in drift_res.verdicts[i : i + batch_size] if v.status == "VIOLATION") / batch_size
        for i in range(0, len(drift_res.verdicts), batch_size)
    ]
    cusum = cusum_detect(rates, baseline_mean=0.08, slack=0.03, threshold=0.10)
    reg_batch = 2000 // batch_size
    delay_batches = (cusum.alert_index - reg_batch) if cusum.alert_index is not None else -1
    print(
        f"[CUSUM Drift] regression_batch={reg_batch}, alert_batch={cusum.alert_index}, delay_calls={delay_batches * batch_size}",
        flush=True,
    )

    realistic_n = min(4000, args.count)
    realistic_calls = generate_dataset(
        count=realistic_n,
        seed=args.seed + 30,
        violation_rate=0.04,
        adversarial_rate=0.05,
        malformed_rate=0.0,
    )
    realistic_res = pipeline.run([sc.payload for sc in realistic_calls], workers=max_w)
    realistic_rep = build_evaluation_report(
        realistic_res, realistic_calls, seed=args.seed + 30, workers=max_w
    )
    rs = realistic_rep.summary
    print(
        f"[Realistic 4% (n={realistic_n})] PASS={rs['pass_count']} VIOLATION={rs['violation_count']} "
        f"NEEDS_REVIEW={rs['needs_review_count']} rate={float(rs['violation_rate']) * 100:.2f}% "
        f"[{float(rs['ci_lower']) * 100:.2f}%, {float(rs['ci_upper']) * 100:.2f}%]",
        flush=True,
    )

    clean_n = min(2000, args.count)
    clean_calls = generate_dataset(
        count=clean_n,
        seed=args.seed + 40,
        violation_rate=0.0,
        adversarial_rate=0.05,
        malformed_rate=0.0,
    )
    clean_res = pipeline.run([sc.payload for sc in clean_calls], workers=max_w)
    clean_rep = build_evaluation_report(clean_res, clean_calls, seed=args.seed + 40, workers=max_w)
    cs = clean_rep.summary
    clean_fp = int(cs["violation_count"]) + int(cs["needs_review_count"])
    clean_r3 = rule_of_three_upper(clean_n)
    print(
        f"[Clean 0% (n={clean_n})] PASS={cs['pass_count']} FP_VIOLATION={cs['violation_count']} "
        f"NEEDS_REVIEW={cs['needs_review_count']} rule_of_three_95_upper<={clean_r3:.5f}",
        flush=True,
    )

    assert last_result is not None
    final_report = build_evaluation_report(last_result, sim_calls, seed=args.seed, workers=max_w)
    render_html_report(final_report, out_dir / "report.html")
    write_prometheus_metrics(final_report, out_dir / "metrics.prom")
    bench_out = out_dir / "bench.json"
    bench_out.write_bytes(
        orjson.dumps(
            {
                "scaling": bench_rows,
                "burst_10k_throughput": round(burst_res.throughput_calls_per_sec, 1),
                "cusum_delay_calls": delay_batches * batch_size,
                "realistic_scenario": {
                    "summary": realistic_rep.summary,
                    "policies": realistic_rep.policy_rows,
                },
                "clean_scenario": {
                    "summary": clean_rep.summary,
                    "false_positives_or_reviews": clean_fp,
                    "rule_of_three_upper_bound": clean_r3,
                    "policies": clean_rep.policy_rows,
                },
                "final_summary": final_report.summary,
                "policies": final_report.policy_rows,
            },
            option=orjson.OPT_INDENT_2,
        )
    )
    print(f"\nBenchmark metrics written to {bench_out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voiceaudit", description="AI Voice Agent Safety & Invariant Verification CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Generate sample calls, audit end-to-end, and produce HTML report")
    p_run.add_argument("--count", type=int, default=10_000)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    p_run.add_argument("--violation-rate", type=float, default=0.10)
    p_run.add_argument("--adversarial-rate", type=float, default=0.05)
    p_run.add_argument("--malformed-rate", type=float, default=0.005)
    p_run.add_argument("--out-dir", type=str, default="out")
    p_run.set_defaults(func=_cmd_run)

    p_audit = sub.add_parser("audit", help="Audit an external JSONL file of call records")
    p_audit.add_argument("--input", required=True, help="Path to calls.jsonl")
    p_audit.add_argument("--out-dir", type=str, default="out")
    p_audit.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    p_audit.set_defaults(func=_cmd_audit)

    p_train = sub.add_parser("train", help="Train and save SHA-256 verified Tier 1 classifier weights")
    p_train.add_argument("--seed", type=int, default=101)
    p_train.add_argument("--out-dir", type=str, default="src/voiceaudit/models")
    p_train.set_defaults(func=_cmd_train)

    p_vc = sub.add_parser("verify-chain", help="Verify tamper-evident SHA-256 audit chain")
    p_vc.add_argument("chain_path", help="Path to audit_chain.jsonl")
    p_vc.set_defaults(func=_cmd_verify_chain)

    p_bench = sub.add_parser("bench", help="Run 100k scaling, burst, and CUSUM drift benchmarks")
    p_bench.add_argument("--count", type=int, default=100_000)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--max-workers", type=int, default=min(8, os.cpu_count() or 4))
    p_bench.add_argument("--out-dir", type=str, default="out")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
