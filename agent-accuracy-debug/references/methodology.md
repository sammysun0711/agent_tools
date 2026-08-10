# MiMo agent accuracy-debug methodology

## Purpose

Use this workflow to turn a broad SWE-bench accuracy symptom into a compact reproducer and an evidence-backed localization. The main artifacts are mini-SWE trajectory logs, preserved OpenAI chat prefixes, request/response JSON, and server configuration metadata.

This is not a SWE-bench operations workflow. Do not spend skill context on rerun bookkeeping, result merging, artifact copying, or final pass-rate accounting unless the user explicitly changes the task.

## Standard sequence

1. Define the accuracy symptom.
   - No parsed tool call.
   - Malformed `<tool_call>` in content or reasoning.
   - `finish_reason=length` before a tool call.
   - Empty/degenerate reasoning or content.
   - Wrong tool or invalid tool arguments.
   - LimitsExceeded or unexpected budget behavior.
   - A config-specific pass/fail or trajectory-quality regression.
2. Preserve the smallest failing evidence.
   - Per-instance mini-SWE log.
   - Exact assistant response that failed the contract.
   - Message prefix immediately before that response.
   - Tool schema and request parameters.
   - Source log hash and cut-point metadata.
3. Rule out service confounders.
   - Check whether the endpoint was alive and returning normal HTTP responses.
   - Look for server fatal/watchdog/OOM/cache markers.
   - If the server was down or returning API errors, classify as service confounder before making an accuracy claim.
4. Replay the prefix.
   - Send the preserved request to the same server shape.
   - A good response has HTTP `200` and exactly one parsed tool call.
   - A reproduced failure has zero parsed tool calls, malformed delimiters, length finish, or degenerate output.
5. Run one-variable A/B tests.
   - Compare MTP/EAGLE on/off.
   - Compare default vs constrained CUDA graph buckets.
   - Compare radix cache on/off.
   - Compare custom all-reduce on/off.
   - Compare quick-reduce settings.
   - Keep the request, prefix, and decoding parameters constant.
6. Localize the boundary.
   - If saved-prefix replay fails, the issue is independent of Docker task execution.
   - If replay passes but full trajectory fails, investigate stateful scheduling, longer context, concurrency, or harness-specific request construction.
   - If only one server shape fails, identify that shape as the current positive reproducer.
7. Validate the fix.
   - Re-run the smallest positive reproducer first.
   - Then run targeted canary coverage.
   - Only then use larger SWE-bench subsets or full runs as confidence checks.
8. Report only supported claims.
   - Confirmed: directly reproduced by saved request.
   - Ruled out: controlled A/B showed no effect.
   - Suspected: correlated but not isolated.
   - Confounded: service/harness failure prevents accuracy conclusion.

## Evidence hierarchy

Prefer, in order:

1. Saved request/response JSON from preserved-prefix replay.
2. Source mini-SWE trajectory log and replay metadata.
3. Server shape: command, environment, commit, model path, and graph/cache/speculative settings.
4. Compact server health/log evidence that rules out service failure.
5. Full SWE-bench aggregate metrics only as downstream validation.

## A/B discipline

- Change one variable at a time.
- Keep the same request JSON, seed behavior, temperature, top-p, max tokens, tool schema, and model path unless the variable under test requires otherwise.
- Record both positive and negative controls.
- Do not infer correctness from a tiny control alone; use it to guide the next targeted test.
