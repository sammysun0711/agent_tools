#!/usr/bin/env python3
"""Replay an SGLang crash snapshot sequence without importing Torch/SGLang.

The tool extracts request payloads through the inert unpickler in
``inspect_crash_dump.py``, sends them to ``/generate`` sequentially, and
compares returned token IDs with the snapshot.  Prompt text is never printed.

For the strongest reproduction, launch a fresh server with the random seed
stored in the snapshot, replay every external request preceding the fault, and
enable ``--strict``.  A sanitizer-enabled server can then survive the original
failure boundary while its log records whether NaN logits were contained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from inspect_crash_dump import _load


REQUEST_FIELDS = (
    "text",
    "input_ids",
    "image_data",
    "video_data",
    "audio_data",
    "sampling_params",
    "stream",
    "return_logprob",
    "logprob_start_len",
    "top_logprobs_num",
    "token_ids_logprob",
    "return_text_in_logprobs",
    "modalities",
    "use_audio_in_video",
)


def _primitive(value: Any, seen: set[int] | None = None) -> Any:
    """Convert inert proxy state to JSON-compatible primitive containers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if seen is None:
        seen = set()
    if id(value) in seen:
        raise ValueError("cycle encountered while converting request payload")
    seen.add(id(value))
    try:
        if isinstance(value, dict):
            return {str(key): _primitive(item, seen) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_primitive(item, seen) for item in value]
        if hasattr(value, "__dict__"):
            return {
                key: _primitive(item, seen)
                for key, item in vars(value).items()
                if not key.startswith("_") and item is not None
            }
    finally:
        seen.remove(id(value))
    raise TypeError(f"cannot convert {type(value).__name__} to JSON")


def _request_payload(index: int, request: Any) -> dict[str, Any]:
    data = vars(request) if hasattr(request, "__dict__") else {}
    payload = {
        field: _primitive(data[field])
        for field in REQUEST_FIELDS
        if field in data and data[field] is not None
    }
    payload["rid"] = f"snapshot-replay-{index}-{uuid.uuid4().hex}"
    return payload


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body)


def _stream_generate(
    url: str, payload: dict[str, Any], timeout: float
) -> tuple[list[int], dict[str, Any] | None, str | None]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    output_ids: list[int] = []
    last_message: dict[str, Any] | None = None
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                message = json.loads(data)
                if not isinstance(message, dict):
                    continue
                last_message = message
                ids = message.get("output_ids")
                if isinstance(ids, list):
                    output_ids = ids
    except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return output_ids, last_message, error


def _common_prefix(left: list[int], right: list[int]) -> int:
    count = 0
    for lhs, rhs in zip(left, right):
        if lhs != rhs:
            break
        count += 1
    return count


def _token_ids_sha256(token_ids: list[int]) -> str:
    """Hash token IDs without exposing decoded request or response text."""
    encoded = ",".join(str(token_id) for token_id in token_ids).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _emit(event: dict[str, Any]) -> None:
    print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--endpoint",
        required=True,
        help="server base URL or explicit /generate URL",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--request-index", type=int)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="repeat the selected request range on the same server (default: 1)",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        help=(
            "override sampling_params.sampling_seed for every selected request; "
            "use this to reproduce the same sampled trajectory across fresh servers"
        ),
    )
    parser.add_argument(
        "--target-prompt-tokens",
        type=int,
        help="expected /tokenize count for the final selected request",
    )
    parser.add_argument(
        "--preserve-interarrival",
        action="store_true",
        help="preserve snapshot request-start gaps (useful for exact reproduction)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="stop when a completed request or target prefix differs from snapshot",
    )
    parser.add_argument(
        "--expect-target-failure",
        action="store_true",
        help="treat a connection failure on the final request as an expected result",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show hashes/lengths without HTTP calls"
    )
    args = parser.parse_args()

    if not args.snapshot.is_file():
        parser.error(f"snapshot is not a file: {args.snapshot}")
    endpoint = args.endpoint.rstrip("/")
    generate_url = endpoint if endpoint.endswith("/generate") else endpoint + "/generate"

    snapshot = _load(args.snapshot)
    requests = snapshot.get("requests")
    if not isinstance(requests, list) or not requests:
        raise ValueError("snapshot has no request records")

    unfinished_with_output = [
        index
        for index, item in enumerate(requests)
        if isinstance(item, (tuple, list))
        and len(item) == 4
        and isinstance(item[1], dict)
        and item[1].get("output_ids")
        and not item[1].get("meta_info")
    ]
    default_target = (
        unfinished_with_output[0]
        if len(unfinished_with_output) == 1
        else len(requests) - 1
    )
    if args.request_index is not None:
        start_index = end_index = args.request_index
    else:
        start_index = args.start_index
        end_index = args.end_index if args.end_index is not None else default_target
    if not (0 <= start_index <= end_index < len(requests)):
        raise ValueError(
            f"invalid request range {start_index}..{end_index}; snapshot has {len(requests)} records"
        )
    if args.attempts < 1:
        raise ValueError("--attempts must be at least 1")
    if args.attempts != 1 and args.preserve_interarrival:
        raise ValueError("--attempts cannot be combined with --preserve-interarrival")

    selected_once = list(range(start_index, end_index + 1))
    selected = selected_once * args.attempts
    _emit(
        {
            "event": "sequence",
            "snapshot": str(args.snapshot.resolve()),
            "start_index": start_index,
            "end_index": end_index,
            "request_count": len(selected),
            "attempts": args.attempts,
            "preserve_interarrival": args.preserve_interarrival,
            "strict": args.strict,
            "sampling_seed": args.sampling_seed,
        }
    )

    first_snapshot_start = requests[start_index][2]
    replay_start = time.monotonic()
    for ordinal, index in enumerate(selected):
        attempt = ordinal // len(selected_once) + 1
        request, expected_output, snapshot_start, _ = requests[index]
        request_data = vars(request) if hasattr(request, "__dict__") else {}
        prompt = request_data.get("text")
        expected_ids = (
            expected_output.get("output_ids", [])
            if isinstance(expected_output, dict)
            else []
        )
        expected_ids = expected_ids if isinstance(expected_ids, list) else []
        expected_meta = (
            expected_output.get("meta_info", {})
            if isinstance(expected_output, dict)
            else {}
        )
        expected_meta = expected_meta if isinstance(expected_meta, dict) else {}
        finished_in_snapshot = expected_meta.get("finish_reason") is not None

        if (
            args.preserve_interarrival
            and not args.dry_run
            and isinstance(snapshot_start, (int, float))
        ):
            desired_offset = snapshot_start - first_snapshot_start
            remaining = desired_offset - (time.monotonic() - replay_start)
            if remaining > 0:
                time.sleep(remaining)

        prompt_hash = (
            hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if isinstance(prompt, str)
            else None
        )
        payload = _request_payload(index, request)
        if args.sampling_seed is not None:
            sampling_params = payload.setdefault("sampling_params", {})
            if not isinstance(sampling_params, dict):
                raise TypeError("request sampling_params is not a mapping")
            sampling_params["sampling_seed"] = args.sampling_seed
        summary = {
            "event": "request",
            "index": index,
            "attempt": attempt,
            "target": index == end_index,
            "prompt_characters": len(prompt) if isinstance(prompt, str) else None,
            "prompt_sha256": prompt_hash,
            "expected_output_tokens": len(expected_ids),
            "expected_output_sha256": _token_ids_sha256(expected_ids),
            "requested_output_tokens": payload.get("sampling_params", {}).get(
                "max_new_tokens"
            ),
            "sampling_seed": args.sampling_seed,
        }
        if args.dry_run:
            _emit({**summary, "status": "dry_run"})
            continue

        if index == end_index and args.target_prompt_tokens is not None:
            if not isinstance(prompt, str):
                raise ValueError("target request does not contain text for /tokenize")
            tokenize_url = generate_url.rsplit("/", 1)[0] + "/tokenize"
            tokenized = _post_json(
                tokenize_url,
                {"prompt": prompt, "add_special_tokens": True},
                args.timeout,
            )
            actual_count = tokenized.get("count") if isinstance(tokenized, dict) else None
            _emit(
                {
                    "event": "tokenize",
                    "index": index,
                    "expected_count": args.target_prompt_tokens,
                    "actual_count": actual_count,
                    "match": actual_count == args.target_prompt_tokens,
                }
            )
            if actual_count != args.target_prompt_tokens:
                return 3

        started = time.monotonic()
        actual_ids, last_message, error = _stream_generate(
            generate_url, payload, args.timeout
        )
        elapsed = time.monotonic() - started
        prefix_tokens = _common_prefix(expected_ids, actual_ids)
        if finished_in_snapshot:
            token_match = actual_ids == expected_ids
        else:
            token_match = actual_ids[: len(expected_ids)] == expected_ids

        result = {**summary, **{
            "status": "error" if error else "finished",
            "elapsed_seconds": round(elapsed, 3),
            "actual_output_tokens": len(actual_ids),
            "actual_output_sha256": _token_ids_sha256(actual_ids),
            "common_prefix_tokens": prefix_tokens,
            "token_match": token_match,
            "error": error,
        }}
        if isinstance(last_message, dict):
            meta = last_message.get("meta_info")
            if isinstance(meta, dict):
                result["actual_prompt_tokens"] = meta.get("prompt_tokens")
                result["finish_reason"] = meta.get("finish_reason")
        requested_output_tokens = summary.get("requested_output_tokens")
        incomplete = (
            error is None
            and result.get("finish_reason") is None
            and isinstance(requested_output_tokens, int)
            and len(actual_ids) < requested_output_tokens
        )
        if incomplete:
            result["status"] = "incomplete"
        _emit(result)

        target_failure_is_expected = (
            index == end_index
            and (error or incomplete)
            and args.expect_target_failure
        )
        if (error or incomplete) and not target_failure_is_expected:
            return 4
        if target_failure_is_expected:
            return 0
        if args.strict and not token_match:
            return 5

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
