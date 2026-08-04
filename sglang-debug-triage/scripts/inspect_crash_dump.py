#!/usr/bin/env python3
"""Inspect an SGLang crash snapshot without importing Torch or SGLang.

SGLang crash snapshots are Python pickles containing ServerArgs and request
objects.  Importing their real classes also imports the GPU software stack,
which is undesirable on a node with a damaged ROCm/KFD state.  This reader
resolves every pickle global to an inert proxy and only reports primitive
request metadata.

Run with ``python3 -S`` so site packages and sitecustomize are not loaded:

    python3 -S inspect_crash_dump.py --snapshot path/to/crash_dump_*.pkl

Only inspect snapshots from a trusted source.  Although globals are replaced
with inert proxies, pickle is not intended as an untrusted interchange format.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any


class _InertProxy:
    """Stand-in for every class/function referenced by the pickle."""

    _pickle_global = "unknown"

    def __new__(cls, *args: Any, **kwargs: Any) -> "_InertProxy":
        obj = super().__new__(cls)
        obj._pickle_args = args
        obj._pickle_kwargs = kwargs
        return obj

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def __setstate__(self, state: Any) -> None:
        self._pickle_state = state
        if isinstance(state, dict):
            self.__dict__.update(state)


class _InertUnpickler(pickle.Unpickler):
    def __init__(self, file: Any) -> None:
        super().__init__(file)
        self._proxy_types: dict[tuple[str, str], type[_InertProxy]] = {}

    def find_class(self, module: str, name: str) -> type[_InertProxy]:
        key = (module, name)
        if key not in self._proxy_types:
            self._proxy_types[key] = type(
                name,
                (_InertProxy,),
                {"_pickle_global": f"{module}.{name}"},
            )
        return self._proxy_types[key]

    def persistent_load(self, pid: Any) -> tuple[str, Any]:
        return ("inert_persistent_id", pid)


def _utc(timestamp: Any) -> str | None:
    if not isinstance(timestamp, (int, float)):
        return None
    return dt.datetime.fromtimestamp(timestamp, dt.timezone.utc).isoformat(
        timespec="milliseconds"
    )


def _request_record(index: int, item: Any) -> dict[str, Any]:
    if not isinstance(item, (tuple, list)) or len(item) != 4:
        return {"index": index, "malformed": True, "item_type": type(item).__name__}

    request, output, start_time, recorded_end_time = item
    request_data = vars(request) if hasattr(request, "__dict__") else {}
    output = output if isinstance(output, dict) else {}
    sampling = request_data.get("sampling_params")
    sampling = sampling if isinstance(sampling, dict) else {}
    meta = output.get("meta_info")
    meta = meta if isinstance(meta, dict) else {}
    output_ids = output.get("output_ids")
    produced_tokens = len(output_ids) if isinstance(output_ids, (list, tuple)) else 0
    finish_reason = meta.get("finish_reason")
    finished = finish_reason is not None
    prompt = request_data.get("text")

    return {
        "index": index,
        "status": "finished" if finished else "unfinished",
        "rid": request_data.get("rid"),
        "start_utc": _utc(start_time),
        # For an unfinished request, SGLang records the later snapshot time in
        # this tuple slot.  Do not mistake it for a request completion time.
        "completion_utc": _utc(recorded_end_time) if finished else None,
        "snapshot_recorded_utc": _utc(recorded_end_time) if not finished else None,
        "prompt_tokens": meta.get("prompt_tokens"),
        "produced_tokens": produced_tokens,
        "requested_output_tokens": sampling.get("max_new_tokens"),
        "temperature": sampling.get("temperature"),
        "top_p": sampling.get("top_p"),
        "top_k": sampling.get("top_k"),
        "min_p": sampling.get("min_p"),
        "stream": request_data.get("stream"),
        "ignore_eos": sampling.get("ignore_eos"),
        "finish_reason": finish_reason,
        "prompt_characters": len(prompt or ""),
        "prompt_sha256": (
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if isinstance(prompt, str)
            else None
        ),
    }


def _load(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        snapshot = _InertUnpickler(stream).load()
    if not isinstance(snapshot, dict):
        raise ValueError(f"expected a dict at pickle root, got {type(snapshot).__name__}")
    return snapshot


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, required=True, help="trusted SGLang crash_dump_*.pkl"
    )
    parser.add_argument(
        "--request-index", type=int, help="emit only the request at this zero-based index"
    )
    parser.add_argument("--rid", help="emit only the request with this request ID")
    parser.add_argument(
        "--all", action="store_true", help="include finished requests in the output"
    )
    parser.add_argument(
        "--include-launch-command",
        action="store_true",
        help="include the launch command stored in the snapshot",
    )
    parser.add_argument("--output", type=Path, help="write JSON to this file")
    args = parser.parse_args()

    if not args.snapshot.is_file():
        parser.error(f"snapshot is not a file: {args.snapshot}")

    snapshot = _load(args.snapshot)
    raw_requests = snapshot.get("requests")
    if not isinstance(raw_requests, list):
        raise ValueError("snapshot has no list-valued 'requests' field")

    records = [_request_record(index, item) for index, item in enumerate(raw_requests)]
    finished_count = sum(record.get("status") == "finished" for record in records)
    unfinished = [record for record in records if record.get("status") == "unfinished"]
    candidates = [record for record in unfinished if record.get("produced_tokens", 0) > 0]

    if args.request_index is not None:
        if not 0 <= args.request_index < len(records):
            parser.error(
                f"--request-index must be in 0..{max(len(records) - 1, 0)}"
            )
        selected = [records[args.request_index]]
    elif args.rid:
        selected = [record for record in records if record.get("rid") == args.rid]
        if not selected:
            raise ValueError(f"request ID not present in snapshot: {args.rid}")
    elif args.all:
        selected = records
    else:
        selected = unfinished

    result: dict[str, Any] = {
        "snapshot": str(args.snapshot.resolve()),
        "snapshot_size_bytes": args.snapshot.stat().st_size,
        "snapshot_sha256": _sha256(args.snapshot),
        "request_count": len(records),
        "finished_count": finished_count,
        "unfinished_count": len(unfinished),
        "likely_faulting_request": candidates[0] if len(candidates) == 1 else None,
        "requests": selected,
    }
    if args.include_launch_command:
        result["launch_command"] = snapshot.get("launch_command")

    rendered = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
