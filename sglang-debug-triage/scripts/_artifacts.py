#!/usr/bin/env python3
"""Internal artifact helpers for the SGLang debugging command wrappers."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SENSITIVE_RE = re.compile(
    r"(?:api[_-]?key|authorization|cookie|credential|password|secret|token)",
    re.IGNORECASE,
)
VALUE_OPTIONS = {
    "--api-key",
    "--authorization",
    "--header",
    "--password",
    "--token",
}
STANDARD_DIRS = (
    "server",
    "client",
    "crash_snapshot",
    "probes",
    "tensors",
    "core_dump/gpu",
    "core_dump/host",
    "core_dump/analysis",
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def default_run_id(tool: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    normalized = re.sub(r"[^a-z0-9]+", "-", tool.lower()).strip("-")
    return f"{stamp}-{normalized}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def redact_args(values: list[str]) -> list[str]:
    redacted: list[str] = []
    hide_next = False
    for value in values:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        option, separator, _option_value = value.partition("=")
        if option.lower() in VALUE_OPTIONS or SENSITIVE_RE.search(option):
            if separator:
                redacted.append(f"{option}=<redacted>")
            else:
                redacted.append(value)
                hide_next = True
        else:
            redacted.append(value)
    return redacted


def environment_snapshot() -> dict[str, str]:
    prefixes = (
        "AITER_",
        "HIP_",
        "HOST_COREDUMP",
        "HSA_",
        "OMP_",
        "ROCR_",
        "SGLANG_",
        "TORCH_",
    )
    selected: dict[str, str] = {}
    for key, value in sorted(os.environ.items()):
        if not key.startswith(prefixes):
            continue
        selected[key] = "<redacted>" if SENSITIVE_RE.search(key) else value
    return selected


def software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "kernel": platform.release(),
    }
    for distribution in ("torch", "sglang", "aiter"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    for candidate in (
        Path("/opt/rocm/.info/version"),
        Path("/opt/rocm/.info/version-dev"),
    ):
        if candidate.is_file():
            versions["rocm"] = candidate.read_text(encoding="utf-8").strip()
            break
    return versions


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def create_run(args: argparse.Namespace) -> int:
    run_id = args.run_id or default_run_id(args.tool)
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            "run ID must start with an alphanumeric character and contain only "
            "letters, digits, '.', '_' or '-'"
        )
    root = args.artifacts_dir.expanduser().resolve()
    run_dir = root / run_id
    root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    for relative in STANDARD_DIRS:
        (run_dir / relative).mkdir(parents=True)

    config = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "tool": args.tool,
        "created_at": utc_now(),
        "host": {"hostname": socket.getfqdn()},
        "software_versions": software_versions(),
        "tool_args": args.tool_arg,
        "forwarded_args": redact_args(args.forwarded),
        "environment": environment_snapshot(),
        "input_sources": [],
    }
    write_json(run_dir / "config.json", config)
    print(run_dir)
    return 0


def reference_source(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    source = args.path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    destination_dir = run_dir / args.destination
    destination_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "label": args.label,
        "mode": "referenced",
        "path": str(source),
        "size_bytes": source.stat().st_size,
        "mtime": dt.datetime.fromtimestamp(
            source.stat().st_mtime, dt.timezone.utc
        ).isoformat(timespec="seconds"),
        "sha256": sha256_file(source),
    }
    if args.copy:
        copied = destination_dir / (args.filename or source.name)
        if copied.exists():
            raise FileExistsError(copied)
        shutil.copy2(source, copied)
        record.update(
            {
                "mode": "copied",
                "copied_path": str(copied.relative_to(run_dir)),
            }
        )
    write_json(destination_dir / "source.json", record)

    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.setdefault("input_sources", []).append(record)
    write_json(config_path, config)
    return 0


def refresh_config(args: argparse.Namespace) -> int:
    config_path = args.run_dir.resolve() / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["environment"] = environment_snapshot()
    config["software_versions"] = software_versions()
    write_json(config_path, config)
    return 0


def parse_detail(values: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"detail must use KEY=VALUE syntax: {item!r}")
        try:
            result[key] = json.loads(value)
        except json.JSONDecodeError:
            result[key] = value
    return result


def finish_run(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    existing_path = run_dir / "summary.json"
    if existing_path.is_file() and args.merge:
        payload = json.loads(existing_path.read_text(encoding="utf-8"))
    else:
        payload = {}
    config_path = run_dir / "config.json"
    started_at = None
    duration_seconds = None
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        started_at = config.get("created_at")
        if isinstance(started_at, str):
            try:
                started = dt.datetime.fromisoformat(started_at)
                duration_seconds = round(
                    (dt.datetime.now(dt.timezone.utc) - started).total_seconds(), 3
                )
            except ValueError:
                duration_seconds = None
    payload.update(
        {
            "schema_version": SCHEMA_VERSION,
            "status": args.status,
            "exit_code": args.exit_code,
            "started_at": started_at,
            "finished_at": utc_now(),
            "duration_seconds": duration_seconds,
        }
    )
    payload.update(parse_detail(args.detail))
    write_json(existing_path, payload)
    return 0


def write_manifest(args: argparse.Namespace) -> int:
    run_dir = args.run_dir.resolve()
    if args.max_hash_bytes is not None and args.max_hash_bytes < 0:
        raise ValueError("--max-hash-bytes must be non-negative")
    records = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        relative = path.relative_to(run_dir)
        stat = path.stat()
        should_skip_hash = (
            args.max_hash_bytes is not None and stat.st_size > args.max_hash_bytes
        )
        record = {
            "path": str(relative),
            "role": str(relative).split("/", 1)[0],
            "size_bytes": stat.st_size,
            "mtime": dt.datetime.fromtimestamp(
                stat.st_mtime, dt.timezone.utc
            ).isoformat(timespec="seconds"),
            "sha256": None if should_skip_hash else sha256_file(path),
            "hash_status": "skipped_size_limit" if should_skip_hash else "computed",
        }
        records.append(record)
    write_json(
        run_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "generated_at": utc_now(),
            "files": records,
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create", help="create a non-overwriting run")
    create.add_argument("--artifacts-dir", type=Path, required=True)
    create.add_argument("--run-id")
    create.add_argument("--tool", required=True)
    create.add_argument("--tool-arg", action="append", default=[])
    create.add_argument("forwarded", nargs=argparse.REMAINDER)
    create.set_defaults(func=create_run)

    source = subparsers.add_parser("reference", help="record an input source")
    source.add_argument("--run-dir", type=Path, required=True)
    source.add_argument("--path", type=Path, required=True)
    source.add_argument("--label", required=True)
    source.add_argument("--destination", default="crash_snapshot")
    source.add_argument("--filename")
    source.add_argument("--copy", action="store_true")
    source.set_defaults(func=reference_source)

    refresh = subparsers.add_parser(
        "refresh", help="refresh effective environment and software versions"
    )
    refresh.add_argument("--run-dir", type=Path, required=True)
    refresh.set_defaults(func=refresh_config)

    finish = subparsers.add_parser("finish", help="write or merge summary.json")
    finish.add_argument("--run-dir", type=Path, required=True)
    finish.add_argument(
        "--status",
        choices=("passed", "failed", "inconclusive", "interrupted", "dry-run"),
        required=True,
    )
    finish.add_argument("--exit-code", type=int, required=True)
    finish.add_argument("--detail", action="append", default=[])
    finish.add_argument("--merge", action="store_true")
    finish.set_defaults(func=finish_run)

    manifest = subparsers.add_parser("manifest", help="hash run artifacts")
    manifest.add_argument("--run-dir", type=Path, required=True)
    manifest.add_argument(
        "--max-hash-bytes",
        type=int,
        help="skip content hashing for files larger than this many bytes",
    )
    manifest.set_defaults(func=write_manifest)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
