# Accuracy-debug artifacts and commands

Use these commands to collect compact evidence for a suspected MiMo/SGLang agent accuracy failure. Avoid broad SWE-bench bookkeeping in this workflow.

## Locate response-contract markers

Given a mini-SWE output directory:

```bash
BASE=/path/to/miniswe/output
grep -RInE \
  "(No tool call found|Expected exactly one tool call|<tool_call>|</tool_call>|LimitsExceeded|finish_reason|ModelQueryError|ReadTimeout|APIConnectionError|InternalServerError)" \
  "$BASE" | tail -n 120 || true
```

Prefer the per-instance log containing the first contract failure. Do not dump the full log unless needed.

## Summarize result statuses only when needed

Use status counts to identify candidate instances, not as the final goal of the skill:

```bash
python3 - <<'PY'
import json
from pathlib import Path
from collections import Counter
p = Path("/path/to/output/results.json")
r = json.loads(p.read_text()) if p.exists() else {}
print("results_count", len(r))
print("status_counts", dict(Counter((v or {}).get("exit_status") for v in r.values())))
for inst, value in sorted(r.items()):
    status = (value or {}).get("exit_status")
    if status and ("LimitsExceeded" in status or "ModelQueryError" in status):
        print(inst, status)
PY
```

## Check minimal server confounders

Inside the SGLang container:

```bash
printf "time_utc=%s\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf "health="
curl -sS --max-time 25 -o /tmp/health.out -w "%{http_code} %{time_total}\n" \
  http://127.0.0.1:30001/health || true
```

Then inspect only the markers relevant to the request window:

```bash
grep -nE \
  "(Traceback|RuntimeError|OutOfMemory|OOM|cache full|No available memory|Health check failed|watchdog|kill_process_tree|detokenizer|POST /v1/chat/completions)" \
  /path/to/server.log | tail -n 120 || true
```

If the endpoint is unhealthy, treat the accuracy conclusion as confounded until a healthy replay reproduces the response-contract failure.

## Build a preserved-prefix request

From the skill root:

```bash
python3 -B scripts/build_miniswe_prefix_request.py \
  --log /path/to/INSTANCE.log \
  --out-dir /tmp/prefix_reproducer \
  --bad-response-index 0
```

This writes:

- `prefix_messages.json`
- `request_openai_chat.json`
- `replay_metadata.json`

Use `--expected-prefix-messages N` when reproducing a known prefix length.

## Run the preserved-prefix sender

For the existing 94-message reproducer:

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

Inspect compact output:

```bash
latest=$(find /tmp -maxdepth 1 -type d -name "mimo_prefix94_run_*" | sort | tail -n 1)
sed -n "1,20p" "$latest/summary.jsonl"
```

The important fields are:

- `http_status`
- `finish_reason`
- `tool_call_count`
- `tool_names`
- `content_len`
- `reasoning_len`
- delimiter windows around `<tool_call>` and related markers

## Record server shape

At minimum capture:

```text
SGLang commit:
model path:
launch script:
MTP/EAGLE:
custom all-reduce:
radix cache:
ROCM_QUICK_REDUCE_QUANTIZATION:
CUDA_GRAPH_BS_DECODE:
overlap schedule:
tokenizer worker num:
temperature/top_p/max_completion_tokens:
request artifact path:
response artifact path:
```

Keep this beside the replay output so A/B results are interpretable.
