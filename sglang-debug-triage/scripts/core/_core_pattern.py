#!/usr/bin/env python3
"""Install, check, and compare-and-restore a Linux core_pattern transaction."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _read_pattern(path: Path) -> str:
    return path.read_text(encoding="utf-8").rstrip("\n")


def _write_pattern(path: Path, value: str) -> None:
    path.write_text(value + "\n", encoding="utf-8")


def _write_exclusive(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value + "\n")


def _write_state(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_history(state_dir: Path, record: dict[str, Any]) -> None:
    payload = {"time": _utc_now(), **record}
    with (state_dir / "core_pattern.history.jsonl").open(
        "a", encoding="utf-8"
    ) as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True))


def _validate_common(pattern_file: Path, state_dir: Path) -> None:
    if not pattern_file.is_file():
        raise ValueError(f"core_pattern file does not exist: {pattern_file}")
    if not state_dir.is_dir():
        raise ValueError(f"state directory does not exist: {state_dir}")


def _load_transaction(state_dir: Path) -> tuple[str, str]:
    before_path = state_dir / "core_pattern.before"
    active_path = state_dir / "core_pattern.active"
    if not before_path.is_file() or not active_path.is_file():
        raise ValueError(f"incomplete core_pattern transaction in {state_dir}")
    return _read_pattern(before_path), _read_pattern(active_path)


def install(pattern_file: Path, state_dir: Path, active: str) -> int:
    _validate_common(pattern_file, state_dir)
    if not active.startswith("/") or "%p" not in active:
        raise ValueError("active core pattern must be absolute and contain %p")
    if "\n" in active or "\x00" in active:
        raise ValueError("active core pattern contains an invalid character")

    before_path = state_dir / "core_pattern.before"
    active_path = state_dir / "core_pattern.active"
    path_path = state_dir / "core_pattern.path"
    for path in (before_path, active_path, path_path):
        if path.exists():
            raise ValueError(f"core_pattern state already exists: {path}")

    before = _read_pattern(pattern_file)
    _write_exclusive(before_path, before)
    _write_exclusive(active_path, active)
    _write_exclusive(path_path, str(pattern_file.resolve()))
    try:
        _write_pattern(pattern_file, active)
        current = _read_pattern(pattern_file)
        if current != active:
            raise OSError(
                f"core_pattern verification failed: expected {active!r}, got {current!r}"
            )
    except OSError as exc:
        current = _read_pattern(pattern_file)
        restored = False
        if current == active:
            try:
                _write_pattern(pattern_file, before)
                restored = _read_pattern(pattern_file) == before
            except OSError:
                restored = False
        _append_history(
            state_dir,
            {
                "action": "install_failed",
                "active": active,
                "before": before,
                "current": current,
                "emergency_restore_succeeded": restored,
                "error": str(exc),
            },
        )
        raise

    _write_state(state_dir / "core_pattern.restore_status", "active")
    _append_history(
        state_dir,
        {"action": "installed", "active": active, "before": before},
    )
    _emit({"status": "installed", "before": before, "active": active})
    return 0


def check(pattern_file: Path, state_dir: Path) -> int:
    _validate_common(pattern_file, state_dir)
    before, active = _load_transaction(state_dir)
    current = _read_pattern(pattern_file)
    if current == before:
        status = "restored"
        exit_code = 0
    elif current == active:
        status = "recovery_required"
        exit_code = 5
    else:
        status = "conflict"
        exit_code = 6
    _emit(
        {
            "status": status,
            "before": before,
            "active": active,
            "current": current,
        }
    )
    return exit_code


def restore(pattern_file: Path, state_dir: Path) -> int:
    _validate_common(pattern_file, state_dir)
    before, active = _load_transaction(state_dir)
    current = _read_pattern(pattern_file)

    if current == before:
        status = "already_restored"
        exit_code = 0
    elif current != active:
        status = "conflict"
        exit_code = 6
    else:
        try:
            _write_pattern(pattern_file, before)
            current = _read_pattern(pattern_file)
            if current != before:
                raise OSError(
                    "core_pattern restore verification failed: "
                    f"expected {before!r}, got {current!r}"
                )
        except OSError as exc:
            status = "restore_failed"
            exit_code = 6
            _append_history(
                state_dir,
                {
                    "action": status,
                    "active": active,
                    "before": before,
                    "current": current,
                    "error": str(exc),
                },
            )
            _write_state(state_dir / "core_pattern.after", current)
            _write_state(state_dir / "core_pattern.restore_status", status)
            print(f"ERROR: {exc}", file=sys.stderr)
            return exit_code
        status = "restored"
        exit_code = 0

    _write_state(state_dir / "core_pattern.after", current)
    _write_state(state_dir / "core_pattern.restore_status", status)
    _append_history(
        state_dir,
        {
            "action": status,
            "active": active,
            "before": before,
            "current": current,
        },
    )
    _emit(
        {
            "status": status,
            "before": before,
            "active": active,
            "current": current,
        }
    )
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("install", "check", "restore"):
        command = subparsers.add_parser(name)
        command.add_argument("--pattern-file", type=Path, required=True)
        command.add_argument("--state-dir", type=Path, required=True)
        if name == "install":
            command.add_argument("--active", required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "install":
            return install(args.pattern_file, args.state_dir, args.active)
        if args.command == "check":
            return check(args.pattern_file, args.state_dir)
        return restore(args.pattern_file, args.state_dir)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
