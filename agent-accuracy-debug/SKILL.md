---
name: agent-accuracy-debug
description: Evidence-driven workflow for debugging MiMo/SGLang agent accuracy regressions in SWE-bench-style trajectories. Use when Codex needs to investigate no-tool or malformed-tool responses, LimitsExceeded/model-budget behavior, long-context tool-call degradation, MTP/EAGLE or CUDA-graph-dependent accuracy changes, preserved mini-SWE message-prefix replay, and one-variable server configuration A/B tests. Focuses on reproducing and localizing model/server accuracy failures, not routine SWE-bench bookkeeping such as rerunning unscored rows, merging result artifacts, copying outputs, or pass-rate reporting.
---

# Agent Accuracy Debug

Use this skill to localize agent accuracy failures to a concrete, replayable boundary. The target outcome is a defensible statement such as: “this exact message prefix under this server shape returns no parsed tool call,” or “this runtime configuration changes the response contract,” not a general SWE-bench operations report.

## Route first

```text
No-tool/malformed-tool response      -> preserve and replay the exact message prefix
Long-context tool-call degradation   -> compare saved-prefix replay across server shapes
LimitsExceeded or budget anomaly     -> inspect trajectory and separate terminal status from markers
Config-dependent accuracy change     -> A/B one runtime variable at a time
MTP/EAGLE/CUDA-graph suspicion       -> replay compact prefix; compare MTP/no-MTP or graph/cache controls
Server symptom during accuracy test  -> collect enough health evidence to rule in/out service failure
Fix validation requested             -> rerun the smallest accuracy reproducer, then targeted canary coverage
```

Use the routed references as needed:

- [methodology.md](references/methodology.md) for the investigation sequence.
- [failure-taxonomy.md](references/failure-taxonomy.md) before labeling an accuracy symptom.
- [artifacts-and-commands.md](references/artifacts-and-commands.md) for compact artifact commands.
- [message-prefix-reproducer.md](references/message-prefix-reproducer.md) before using `scripts/build_miniswe_prefix_request.py` or `scripts/send_saved_prefix_request.py`.
- [use-cases.md](references/use-cases.md) for concrete accuracy-debug task patterns.
- [mimo-swe-bench-debug.md](references/mimo-swe-bench-debug.md) for the MiMo SWE-bench MTP/EAGLE case study.

## Boundaries

This skill is not the right tool for routine SWE-bench operations:

- rerunning unscored/container-start rows;
- merging rerun data into a full-run artifact;
- copying experiment outputs to the host;
- computing final pass-rate reports;
- cleaning/stopping orphan runners except as part of an explicitly requested operational task.

If the active problem is only bookkeeping or infrastructure hygiene, do that work directly without invoking this accuracy-debug workflow.

## Operating rules

1. Preserve the smallest evidence that reproduces the accuracy symptom: per-instance log, message prefix, request JSON, response JSON, server launch shape, and hashes when useful.
2. Do not change multiple runtime variables at once unless the user explicitly requests a bundled experiment.
3. Separate evidence from interpretation: raw response contract first, then hypothesis.
4. Treat Docker startup, file-copy, result-merge, and task-container failures as non-accuracy confounders. Classify them and stop; do not fold them into the model/server accuracy claim.
5. Treat `/health` failures as confounder evidence, not the accuracy root cause. Correlate with request progress and server logs.
6. Prefer compact replay over full SWE-bench reruns once an accuracy signature is identified.

## Accuracy evidence checklist

Collect only what supports or rules out the suspected accuracy failure:

- exact instance ID and trajectory log path;
- assistant response failure mode: no parsed tool call, malformed marker, length finish, empty/degenerate content, wrong tool, repeated invalid tool schema, or budget/limit behavior;
- preserved message count, cut point, request parameters, and tool schema;
- response summary: HTTP status, finish reason, parsed tool-call count, tool names, content/reasoning length, token windows around tool delimiters;
- server shape: MTP/EAGLE on/off, custom all-reduce, radix cache, quick-reduce, overlap, CUDA graph buckets, tokenizer workers, model path, commit;
- minimal health confounders: `/health`, server fatal/watchdog markers, request completion progress.

## Preserved-prefix replay discipline

Use preserved-prefix replay when a mini-SWE trajectory produces `No tool call found`, malformed `<tool_call>`, empty reasoning/content, or `finish_reason=length` with no parsed tool call.

The key question is narrow: with the exact mini-SWE message prefix and tool schema, does the server return exactly one parsed tool call? If not, the replay is a compact model/server accuracy reproducer independent of Docker/task execution.

Use [message-prefix-reproducer.md](references/message-prefix-reproducer.md) before regenerating or sending saved-prefix requests. Prefer the bundled scripts:

- `scripts/build_miniswe_prefix_request.py` to extract a request from a mini-SWE log.
- `scripts/send_saved_prefix_request.py` to send a saved request and summarize the response contract.

## Reporting format

Lead with the accuracy conclusion:

- confirmed symptom and reproduction condition;
- exact request/prefix artifact path;
- response contract result;
- server shape and commit;
- control result, if available;
- variables ruled in or out;
- remaining uncertainty.