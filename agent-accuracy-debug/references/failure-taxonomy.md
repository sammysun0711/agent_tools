# Accuracy failure taxonomy

Use this taxonomy to decide whether a symptom belongs in the accuracy-debug workflow.

## Response-contract failures

Primary accuracy-debug targets:

- mini-SWE reports `No tool call found in assistant response`;
- logs contain `Expected exactly one tool call`;
- assistant content or reasoning contains malformed `<tool_call>` / `</tool_call>` delimiters;
- `finish_reason=length` appears before a parsed tool call;
- response has empty or degenerate reasoning/content with no parsed tool call;
- response chooses the wrong tool or emits invalid tool-call arguments.

Next step: preserve the prefix immediately before the bad assistant response and replay it against the same server shape.

## Long-context tool-call degradation

Evidence:

- short tool canaries pass;
- long mini-SWE trajectory reaches no-tool/malformed-tool behavior;
- the same preserved long prefix fails under one server shape and passes under a control shape.

Next step: compare saved-prefix replay across MTP/EAGLE, CUDA graph, radix cache, quick-reduce, and custom all-reduce settings.

## LimitsExceeded or budget behavior

Evidence:

- terminal status contains `LimitsExceeded`;
- trajectory reaches step/budget limit without submission;
- model loops or repeatedly emits invalid/non-progressing tool calls;
- marker-only text mentions `LimitsExceeded` but terminal status is different.

Debug rule:

- Inspect terminal status and trajectory context before labeling it a model-budget problem.
- If the endpoint failed or mini-SWE could not query the model, classify as service confounder.
- If the model kept responding but failed to make progress, keep it in accuracy-debug scope.

## Normal scored model failure

Evidence:

- valid tool-call trajectory;
- patch submitted;
- result is `Submitted - Fail`.

This is usually not enough for this skill. Use this workflow only if there is a response-contract, long-context, budget, or configuration-dependent accuracy symptom inside the trajectory.

## Service confounders

Evidence:

- `ModelQueryError`;
- `APIConnectionError`;
- `ReadTimeout`;
- `APITimeoutError`;
- `InternalServerError`;
- connection refused/reset after server exit;
- server watchdog/fatal/OOM/cache/no-memory marker during the relevant request.

Classify as a service confounder unless the response body itself proves an accuracy-contract failure. Collect enough evidence to avoid mislabeling, then switch to an SGLang service-debug workflow if needed.

## Non-accuracy infrastructure confounders

Evidence:

- Docker startup timeout;
- Docker exit status `125`;
- task container never starts meaningful work;
- file-copy or result-merge issue;
- missing `results.json` row caused by harness startup/save-path behavior.

These are not accuracy-debug targets. Classify them as non-accuracy infrastructure issues and do not use them to support a model/server accuracy claim.
