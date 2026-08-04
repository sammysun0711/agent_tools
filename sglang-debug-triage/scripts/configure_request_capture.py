#!/usr/bin/env python3
"""Configure request capture on an already-running SGLang server safely."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any


def _endpoint_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise argparse.ArgumentTypeError("endpoint must be an HTTP(S) server base URL")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise argparse.ArgumentTypeError(
            "endpoint must not contain an API path, query, or fragment"
        )
    return value.rstrip("/")


def _server_path(value: str) -> str:
    if not value.startswith("/"):
        raise argparse.ArgumentTypeError(
            "dump paths must be absolute paths on the SGLang server"
        )
    path = PurePosixPath(value)
    if path == PurePosixPath("/"):
        raise argparse.ArgumentTypeError("dump paths must not be the server root")
    if ".." in path.parts or any(ord(character) < 32 for character in value):
        raise argparse.ArgumentTypeError(
            "dump paths must not contain parent traversal or control characters"
        )
    return value


def _write_receipt(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        type=_endpoint_url,
        required=True,
        help="SGLang server base URL, for example http://127.0.0.1:30000",
    )
    parser.add_argument(
        "--crash-dump-dir",
        type=_server_path,
        help="server-side directory for the last five minutes and unfinished requests",
    )
    parser.add_argument(
        "--completed-dump-dir",
        type=_server_path,
        help="server-side directory for periodic completed-request snapshots",
    )
    parser.add_argument(
        "--completed-dump-threshold",
        type=int,
        default=1,
        help="completed requests per snapshot (default: 1)",
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="HTTP timeout in seconds"
    )
    parser.add_argument(
        "--receipt", type=Path, help="write a JSON configuration receipt after success"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the request without contacting the server or creating files",
    )
    args = parser.parse_args()

    if args.crash_dump_dir is None and args.completed_dump_dir is None:
        parser.error("provide --crash-dump-dir, --completed-dump-dir, or both")
    if args.completed_dump_threshold < 1:
        parser.error("--completed-dump-threshold must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.receipt is not None and args.receipt.expanduser().exists():
        parser.error(f"--receipt already exists: {args.receipt}")

    payload: dict[str, Any] = {}
    if args.crash_dump_dir is not None:
        payload["crash_dump_folder"] = args.crash_dump_dir
    if args.completed_dump_dir is not None:
        payload["dump_requests_folder"] = args.completed_dump_dir
        payload["dump_requests_threshold"] = args.completed_dump_threshold

    url = args.endpoint + "/configure_logging"
    print(
        "WARNING: request snapshots can contain raw prompts and completions; "
        "protect the configured directories.",
        file=sys.stderr,
    )
    print(
        "NOTE: disable SGLANG_PYSPY_DUMP_BEFORE_CRASH and "
        "SGLANG_CUDA_COREDUMP_BEFORE_CRASH in the server environment when "
        "request capture is the only objective.",
        file=sys.stderr,
    )

    if args.dry_run:
        print(
            json.dumps(
                {"event": "dry_run", "method": "POST", "url": url, "payload": payload},
                sort_keys=True,
            )
        )
        return 0

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            status_code = response.status
            raw_response = response.read().decode("utf-8", errors="replace")
    except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
        print(f"ERROR: request-capture configuration failed: {exc}", file=sys.stderr)
        return 4

    try:
        response_body: Any = json.loads(raw_response) if raw_response else None
    except json.JSONDecodeError:
        response_body = raw_response

    receipt = {
        "schema_version": 1,
        "configured_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "endpoint": args.endpoint,
        "request": payload,
        "response_status": status_code,
        "response": response_body,
    }
    if args.receipt is not None:
        try:
            _write_receipt(args.receipt, receipt)
        except OSError as exc:
            print(f"ERROR: could not write receipt: {exc}", file=sys.stderr)
            return 2

    print(json.dumps({"event": "configured", **receipt}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
