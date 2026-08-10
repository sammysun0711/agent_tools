#!/usr/bin/env python3
"""Send the saved 94-message prefix request to a running SGLang endpoint."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import shutil
import sys
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any


DEFAULT_BASE_URL = os.environ.get("MIMO_CANARY_BASE_URL", "http://127.0.0.1:30001/v1")
SKILL_DIR = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_REQUEST = (
    SKILL_DIR / "assets" / "mimo-prefix94" / "request_94_prefix_openai_chat.json"
)


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def endpoint_from_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def post_json(
    url: str, payload: dict[str, Any], timeout: float
) -> tuple[int, dict[str, Any], float]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.monotonic() - start
            return resp.status, json.loads(raw), elapsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        elapsed = time.monotonic() - start
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw_error": raw}
        return exc.code, data, elapsed


def extract_choice(data: dict[str, Any]) -> dict[str, Any]:
    try:
        return data["choices"][0]
    except (KeyError, IndexError, TypeError):
        return {}


def token_texts_from_response(choice: dict[str, Any]) -> list[str]:
    texts: list[str] = []

    logprobs = choice.get("logprobs") or {}
    for item in logprobs.get("content") or []:
        token = item.get("token")
        if token is not None:
            texts.append(str(token))

    meta = choice.get("meta_info") or {}
    for item in meta.get("output_token_logprobs") or []:
        # SGLang meta logprobs are commonly tuples/lists like
        # [logprob, token_id, token_text]. Keep this tolerant.
        if isinstance(item, (list, tuple)) and len(item) >= 3 and item[2] is not None:
            texts.append(str(item[2]))

    return texts


def windows_around_markers(
    texts: list[str], markers: list[str], radius: int
) -> dict[str, list[str]]:
    joined = "".join(texts)
    windows: dict[str, list[str]] = {}
    if not texts:
        return windows

    char_offsets: list[int] = []
    pos = 0
    for token in texts:
        char_offsets.append(pos)
        pos += len(token)

    for marker in markers:
        idx = joined.find(marker)
        if idx == -1:
            continue
        token_idx = 0
        for i, offset in enumerate(char_offsets):
            if offset <= idx:
                token_idx = i
            else:
                break
        lo = max(0, token_idx - radius)
        hi = min(len(texts), token_idx + radius + 1)
        windows[marker] = texts[lo:hi]
    return windows


def summarize_response(
    status: int, data: dict[str, Any], elapsed: float, args: argparse.Namespace
) -> dict[str, Any]:
    choice = extract_choice(data)
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    tool_calls = message.get("tool_calls") or []
    meta = choice.get("meta_info") or {}
    usage = data.get("usage") or {}
    token_texts = token_texts_from_response(choice)

    spec_keys = [
        "spec_accept_rate",
        "spec_accept_length",
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
        "spec_verify_ct",
        "spec_correct_drafts_histogram",
    ]

    marker_terms = [
        "</think>",
        "<tool_call>",
        "</tool_call>",
        args.marker,
        "<function=editor>",
        "<function=bash>",
        "<function=finish>",
        "<function=field>",
        "<parameter=view_range>",
        "<parameter=command>",
    ]

    return {
        "scenario": args.scenario,
        "http_status": status,
        "elapsed_s": round(elapsed, 3),
        "finish_reason": choice.get("finish_reason"),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "tool_call_count": len(tool_calls),
        "tool_names": [
            ((tc.get("function") or {}).get("name") if isinstance(tc, dict) else None)
            for tc in tool_calls
        ],
        "content_preview": content[:240],
        "reasoning_preview": reasoning[:240],
        "has_tool_call_marker_in_content": "<tool_call>" in content,
        "has_tool_call_marker_in_reasoning": "<tool_call>" in reasoning,
        "usage": usage,
        "spec": {key: meta.get(key) for key in spec_keys if key in meta},
        "completion_tokens_meta": meta.get("completion_tokens"),
        "output_token_tail": token_texts[-80:],
        "delimiter_windows": windows_around_markers(
            token_texts,
            marker_terms,
            args.token_window_radius,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--request", type=pathlib.Path, default=DEFAULT_REQUEST)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path.cwd() / f"prefix_replay_run_{utc_stamp()}",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override. For --n > 1, request i uses seed+i.",
    )
    parser.add_argument("--token-window-radius", type=int, default=12)
    return parser.parse_args()


def load_request(path: pathlib.Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"request JSON must be an object: {path}")
    if "messages" not in data:
        raise SystemExit(f"request JSON has no messages field: {path}")
    return data


def main() -> int:
    args = parse_args()
    request_path = args.request.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    template_payload = load_request(request_path)
    shutil.copy2(request_path, out_dir / "request_template.json")

    endpoint = endpoint_from_base_url(args.base_url)
    summary_args = SimpleNamespace(
        scenario="message_prefix_94",
        marker="MI300X_PREFIX_94",
        token_window_radius=args.token_window_radius,
    )

    summary_path = out_dir / "summary.jsonl"
    failures = 0
    with summary_path.open("w", encoding="utf-8") as summary_file:
        for idx in range(args.n):
            payload = json.loads(json.dumps(template_payload, ensure_ascii=False))
            if args.seed is not None:
                payload["seed"] = args.seed + idx

            per_request_path = out_dir / f"request_{idx:03d}.json"
            response_path = out_dir / f"response_{idx:03d}.json"
            per_request_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            status, data, elapsed = post_json(endpoint, payload, args.timeout)
            response_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            summary = summarize_response(status, data, elapsed, summary_args)
            summary.update(
                {
                    "idx": idx,
                    "request_path": str(per_request_path),
                    "response_path": str(response_path),
                    "prefix_messages": len(payload.get("messages") or []),
                    "reproduced_issue": not (
                        status == 200 and summary.get("tool_call_count") == 1
                    ),
                }
            )
            summary_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
            summary_file.flush()

            if summary["reproduced_issue"]:
                failures += 1

            print(
                f"[{idx:03d}] status={status} elapsed={elapsed:.1f}s "
                f"finish={summary.get('finish_reason')} "
                f"tools={summary['tool_call_count']} tool_names={summary['tool_names']} "
                f"reasoning_len={summary['reasoning_len']} content_len={summary['content_len']} "
                f"reproduced_issue={summary['reproduced_issue']}",
                flush=True,
            )

    print(f"out_dir={out_dir}")
    print(f"summary={summary_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
