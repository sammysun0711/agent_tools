# Accuracy-debug use cases

This skill captures the focused debug workflows from the MiMo SWE-bench investigation. It intentionally excludes routine run management, rerun bookkeeping, result merging, and final score reporting.

## 1. Debug no-tool or malformed-tool responses

User asks:

```text
save the preserved message prefix
show how to reproduce the issue with preserved prefix
why did mini-SWE say no tool call found?
```

Agent should:

- locate the first bad assistant response in the per-instance log;
- use `scripts/build_miniswe_prefix_request.py` to cut the message prefix immediately before that response;
- save prefix messages, request JSON, metadata, and source hash;
- use `scripts/send_saved_prefix_request.py` to send the saved request to a ready server;
- classify by parsed tool-call count, finish reason, and delimiter markers.

## 2. Compare MTP/EAGLE or CUDA-graph accuracy behavior

User asks:

```text
does this fail only with MTP?
try default CUDA graph buckets versus limited graph buckets
compare radix cache/custom all-reduce/quick-reduce for this prefix
```

Agent should:

- hold the saved request constant;
- change one server variable at a time;
- wait for the requested graph capture mode to finish before replay;
- record exact launch shape and commit;
- compare response contract fields, not only pass/fail.

## 3. Investigate LimitsExceeded as an accuracy symptom

User asks:

```text
is this real limited exceed or a model/server issue?
why did this case hit the limit?
```

Agent should:

- inspect terminal status and trajectory context;
- check whether the model kept returning valid responses;
- identify loops, invalid repeated tool calls, or non-progressing reasoning;
- rule out API/server failure before calling it model-budget behavior.

## 4. Rule out server-health confounders

User asks:

```text
does the server crash explain this accuracy failure?
is this a capacity limit or response-quality issue?
```

Agent should:

- check `/health`, recent server errors, request progress, and watchdog/fatal markers;
- inspect KV/SWA pressure only to rule out capacity as a confounder;
- avoid turning the investigation into general server-debug unless service failure is confirmed.

## 5. Write an accuracy diagnosis

User asks:

```text
summarize the accuracy issue
write the reproducer section
what can we claim from this A/B?
```

Agent should:

- state the confirmed response-contract symptom;
- cite the request/response artifacts;
- list positive and negative server shapes;
- identify the smallest reproducer;
- separate confirmed, suspected, ruled out, and confounded claims.
