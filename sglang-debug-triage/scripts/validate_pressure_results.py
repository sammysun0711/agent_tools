#!/usr/bin/env python3
"""Validate native SGLang serving benchmark JSONL and write a run summary."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


FATAL_PATTERNS = {
    "device_assert": re.compile(r"device-side assert|Assertion.*probability tensor", re.I),
    "hsa_exception": re.compile(r"HSA_STATUS_ERROR_EXCEPTION|GPU core dump", re.I),
    "nonfinite": re.compile(r"NaN detected!|Non-finite tensor|all-NaN", re.I),
    "fatal_python": re.compile(r"Traceback \(most recent call last\)|Fatal Python error", re.I),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        records.append(value)
    if not records:
        raise ValueError(f"no benchmark records in {path}")
    return records


def scan_log(path: Path | None) -> dict[str, int]:
    counts = {name: 0 for name in FATAL_PATTERNS}
    if path is None or not path.is_file():
        return counts
    text = path.read_text(encoding="utf-8", errors="replace")
    for name, pattern in FATAL_PATTERNS.items():
        counts[name] = len(pattern.findall(text))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-requests", type=int)
    parser.add_argument("--benchmark-exit-code", type=int, default=0)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require every expected request and reject any fatal server marker",
    )
    args = parser.parse_args()

    if args.expected_requests is not None and args.expected_requests < 1:
        parser.error("--expected-requests must be positive")
    try:
        records = read_jsonl(args.results)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    completed = sum(
        value for record in records if isinstance((value := record.get("completed")), int)
    )
    expected = args.expected_requests
    failed_requests = max(expected - completed, 0) if expected is not None else None
    markers = scan_log(args.server_log)
    fatal_marker_count = sum(markers.values())

    passed = args.benchmark_exit_code == 0 and completed > 0
    if expected is not None and completed != expected:
        passed = False
    if args.strict and fatal_marker_count:
        passed = False

    metrics = []
    metric_keys = (
        "request_rate",
        "max_concurrency",
        "duration",
        "completed",
        "request_throughput",
        "input_throughput",
        "output_throughput",
        "mean_e2e_latency_ms",
        "p99_e2e_latency_ms",
        "mean_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "p99_tpot_ms",
    )
    for record in records:
        metrics.append({key: record.get(key) for key in metric_keys if key in record})

    summary = {
        "schema_version": 1,
        "status": "passed" if passed else "failed",
        "benchmark_exit_code": args.benchmark_exit_code,
        "benchmark_records": len(records),
        "expected_requests": expected,
        "completed_requests": completed,
        "failed_requests": failed_requests,
        "server_markers": markers,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if passed else 4


if __name__ == "__main__":
    raise SystemExit(main())
