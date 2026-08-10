# Preserved message-prefix reproducer

Use this workflow when mini-SWE reaches a long-context state where the assistant response has no parsed tool call, a malformed tool call, or degenerate content/reasoning.

## Source material

Historical workspace path from the skill root:

```text
../../swe-bench-experiements/message-prefix-reproducer
```

Skill-local reusable files:

- `../scripts/build_miniswe_prefix_request.py`: standalone prefix/request builder.
- `../scripts/send_saved_prefix_request.py`: saved-request sender and response summarizer.
- `../assets/mimo-prefix94/prefix_94_messages.json`: preserved OpenAI chat messages.
- `../assets/mimo-prefix94/request_94_prefix_openai_chat.json`: ready-to-send `/v1/chat/completions` payload.
- `../assets/mimo-prefix94/replay_metadata.json`: source log hash, cut point, and request parameters.

The known preserved-prefix case cuts immediately before the first response mini-SWE reported as:

```text
No tool call found in assistant response
```

Known metadata:

- `prefix_messages=94`
- `total_blocks=118`
- no-tool assistant block indices: `94`, `98`, `104`, `110`, `114`
- model: `/models/MiMo-V2.5-Pro/`
- tools: `bash`, `finish`, `editor`
- `tool_choice=auto`
- `parallel_tool_calls=false`
- `temperature=1.0`
- `top_p=0.95`
- `max_completion_tokens=4096`
- `chat_template_kwargs={"enable_thinking": true}`
- `return_meta_info=true`
- `logprobs=true`

## Regenerate artifacts

Run from the skill root:

```bash
cd /path/to/agent-accuracy-debug
python3 -B scripts/build_miniswe_prefix_request.py \
  --log /path/to/mini-swe-instance.log \
  --out-dir /tmp/prefix_reproducer \
  --expected-prefix-messages 94
python3 -m json.tool /tmp/prefix_reproducer/prefix_messages.json >/dev/null
python3 -m json.tool /tmp/prefix_reproducer/request_openai_chat.json >/dev/null
python3 -m json.tool /tmp/prefix_reproducer/replay_metadata.json >/dev/null
```

## Send saved request

Against a ready server inside the inference container, run from a location where the skill folder is visible:

```bash
docker exec mimo-mi300x-opt bash -lc '
cd /root/workspace/mimo-opt/agent_tools/agent-accuracy-debug
python3 -B scripts/send_saved_prefix_request.py \
  --base-url http://127.0.0.1:30001/v1 \
  --request assets/mimo-prefix94/request_94_prefix_openai_chat.json \
  --out-dir /tmp/mimo_prefix94_run_$(date -u +%Y%m%dT%H%M%SZ) \
  --timeout 600 \
  --n 3
'
```

The sender exits nonzero if any request reproduces the issue. For this reproducer, a failure means the server did not return exactly one parsed tool call.

## Interpret result

Expected good behavior:

- HTTP `200`
- `tool_call_count=1`
- valid tool name among mini-SWE tools

Reproduced failure:

- `tool_call_count=0`
- malformed `<tool_call>` marker in content or reasoning
- `finish_reason=length` with no parsed tool call
- empty/degenerate content or reasoning with no parsed tool call

Use a control server shape when possible. A no-MTP control should normally return one parsed tool call for the same saved prefix. If both failing and control shapes fail, suspect request/template/tool schema mismatch before blaming MTP/EAGLE.

## Preserve new prefix cases

For a new no-tool/malformed-tool case:

1. Identify the per-instance mini-SWE log.
2. Cut immediately before the bad assistant response.
3. Save the message array, request JSON, source log hash, cut index, and request parameters.
4. Keep the reproducer independent of full mini-SWE/Docker task execution.
5. Compare at least one failing server shape and one control shape.
