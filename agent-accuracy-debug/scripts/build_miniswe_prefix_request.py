#!/usr/bin/env python3
"""Build an OpenAI chat request from a mini-SWE trajectory prefix.

This script is intentionally standalone. It parses the text `.log` emitted by
mini-SWE-agent, cuts the conversation immediately before a selected bad
assistant response, converts the prefix into OpenAI chat messages, and writes a
ready-to-send `/v1/chat/completions` request.

By default, the mini-SWE tool schema is loaded from the skill-local preserved
MiMo prefix-94 request asset. Pass `--tools-from-request` to use another saved
request shape.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import re
import sys
from typing import Any


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
DEFAULT_TOOLS_REQUEST = (
    SKILL_DIR / "assets" / "mimo-prefix94" / "request_94_prefix_openai_chat.json"
)
ROLE_RE = re.compile(r"^\d\d-\d\d \d\d:\d\d:\d\d - ROLE: (System|User|Assistant|Tool)$")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args_literal(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        return {}
    try:
        value = ast.literal_eval(text)
    except Exception:
        return {"_raw_args": text}
    return value if isinstance(value, dict) else {"_raw_args": value}


def parse_miniswe_log(path: pathlib.Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0

    while i < len(lines):
        match = ROLE_RE.match(lines[i])
        if not match:
            i += 1
            continue

        role = match.group(1).lower()
        i += 1

        if i < len(lines) and lines[i] == "":
            i += 1
        if i >= len(lines) or not lines[i].startswith("CONTENT:"):
            continue

        first_content = lines[i][len("CONTENT:") :]
        content_lines = [first_content[1:] if first_content.startswith(" ") else first_content]
        i += 1

        while i < len(lines) and not lines[i].startswith("ARGS:"):
            content_lines.append(lines[i])
            i += 1

        call_args: dict[str, Any] = {}
        if i < len(lines) and lines[i].startswith("ARGS:"):
            args_text = lines[i][len("ARGS:") :].strip()
            call_args = parse_args_literal(args_text)
            i += 1

        blocks.append(
            {
                "role": role,
                "content": "\n".join(content_lines).strip("\n"),
                "args": call_args,
            }
        )

    return blocks


def block_to_message(block: dict[str, Any]) -> dict[str, Any]:
    role = block["role"]
    args = block.get("args") or {}
    message: dict[str, Any] = {"role": role, "content": block.get("content") or ""}

    if role == "assistant":
        if "tool_calls" in args:
            message["tool_calls"] = args["tool_calls"]
        if "function_call" in args:
            message["function_call"] = args["function_call"]
        if "reasoning_content" in args:
            message["reasoning_content"] = args["reasoning_content"]
    elif role == "tool":
        if "name" in args:
            message["name"] = args["name"]
        if "tool_call_id" in args:
            message["tool_call_id"] = args["tool_call_id"]

    return message


def find_bad_assistant_indices(blocks: list[dict[str, Any]]) -> list[int]:
    markers = [
        "No tool call found in assistant response",
        "Expected exactly one tool call",
    ]
    indices: list[int] = []
    for idx, block in enumerate(blocks):
        if block.get("role") != "user":
            continue
        content = block.get("content") or ""
        if not any(marker in content for marker in markers):
            continue
        for j in range(idx - 1, -1, -1):
            if blocks[j].get("role") == "assistant":
                indices.append(j)
                break
    return indices


def load_tools(path: pathlib.Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tools = data.get("tools")
    if not isinstance(tools, list) or not tools:
        raise SystemExit(f"request has no non-empty tools array: {path}")
    return tools


def build_payload(messages: list[dict[str, Any]], tools: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": args.tool_choice,
        "parallel_tool_calls": False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_completion_tokens": args.max_completion_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "return_meta_info": True,
        "logprobs": True,
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=pathlib.Path, required=True, help="mini-SWE per-instance .log file")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--model", default="/models/MiMo-V2.5-Pro/")
    parser.add_argument("--tools-from-request", type=pathlib.Path, default=DEFAULT_TOOLS_REQUEST)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--tool-choice", choices=["auto", "required", "none"], default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bad-response-index", type=int, default=0)
    parser.add_argument(
        "--prefix-block-index",
        type=int,
        default=None,
        help="Override cut point. Include blocks before this block index.",
    )
    parser.add_argument(
        "--expected-prefix-messages",
        type=int,
        default=None,
        help="Fail if the generated prefix length differs from this value.",
    )
    parser.add_argument("--prefix-file", default="prefix_messages.json")
    parser.add_argument("--request-file", default="request_openai_chat.json")
    parser.add_argument("--metadata-file", default="replay_metadata.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_log = args.log.resolve()
    tools_request = args.tools_from_request.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks = parse_miniswe_log(source_log)
    bad_indices = find_bad_assistant_indices(blocks)
    if args.prefix_block_index is None:
        if args.bad_response_index >= len(bad_indices):
            raise SystemExit(
                f"requested bad response index {args.bad_response_index}, "
                f"but found only {len(bad_indices)} bad assistant responses"
            )
        cut_idx = bad_indices[args.bad_response_index]
    else:
        cut_idx = args.prefix_block_index

    messages = [block_to_message(block) for block in blocks[:cut_idx]]
    if args.expected_prefix_messages is not None and len(messages) != args.expected_prefix_messages:
        raise SystemExit(
            f"expected {args.expected_prefix_messages} prefix messages, got {len(messages)}"
        )

    tools = load_tools(tools_request)
    payload = build_payload(messages, tools, args)

    prefix_path = out_dir / args.prefix_file
    request_path = out_dir / args.request_file
    metadata_path = out_dir / args.metadata_file

    prefix_path.write_text(json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8")
    request_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    metadata = {
        "source_log": str(source_log),
        "source_log_sha256": sha256_file(source_log),
        "tools_from_request": str(tools_request),
        "tools_from_request_sha256": sha256_file(tools_request),
        "total_blocks": len(blocks),
        "bad_assistant_block_indices": bad_indices,
        "selected_bad_response_index": args.bad_response_index,
        "cut_block_index": cut_idx,
        "prefix_blocks": cut_idx,
        "prefix_messages": len(messages),
        "last_prefix_roles": [message.get("role") for message in messages[-12:]],
        "request_parameters": {
            "model": payload["model"],
            "tool_choice": payload["tool_choice"],
            "parallel_tool_calls": payload["parallel_tool_calls"],
            "temperature": payload["temperature"],
            "top_p": payload["top_p"],
            "max_completion_tokens": payload["max_completion_tokens"],
            "chat_template_kwargs": payload["chat_template_kwargs"],
            "return_meta_info": payload["return_meta_info"],
            "logprobs": payload["logprobs"],
            "seed": payload.get("seed"),
        },
        "artifacts": {
            "prefix_messages": str(prefix_path),
            "chat_completion_request": str(request_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
