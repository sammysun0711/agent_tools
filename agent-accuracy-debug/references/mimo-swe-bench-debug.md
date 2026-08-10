# MiMo SWE-bench MTP/EAGLE accuracy-debug case study

## Contents

1. Outcome
2. Failure chain
3. Compact reproducer
4. Localization
5. Root cause framing
6. Decisive validation
7. What was not the fix
8. Lessons

## 1. Outcome

The validated MiMo SWE-bench recovery was a sampling-correctness fix for HIP
MTP/EAGLE verification under non-greedy mini-SWE requests. On HIP/ROCm, MiMo's
`speculative_eagle_topk=1` path must not silently force greedy EAGLE
verification when the request uses non-greedy sampling (`temperature=1.0`,
`top_p≈0.95`). The validated local cleanup path was gated by:

```text
SGLANG_MIMO_EAGLE_HIP_NONGREEDY_VERIFY=1
```

and used a Python/Torch target-only stochastic verifier equivalent to the CUDA
stochastic EAGLE topk=1 behavior for the MiMo shape.

The final MI300X full SWE-bench run with this fix and the validated launch
shape completed with no `LimitsExceeded` terminal results. The merged final
artifact scored all 500 tasks:

```text
Submitted - Pass: 378
Submitted - Fail: 122
LimitsExceeded: 0
```

This case study is about the accuracy-debug method and evidence chain. It is
not a run-operations recipe for merging, copying, or final scorekeeping.

## 2. Failure chain

The customer symptom was many MI300X SWE-bench tasks ending in
`LimitsExceeded`, while H200 references submitted normal patches for the same
workload. The important accuracy suspicion was not KV/SWA capacity:

```text
HIP non-greedy mini-SWE request
-> EAGLE verification silently uses greedy verifier on ROCm
-> accepted-token path no longer preserves target sampling distribution
-> agent trajectory shifts into wandering/tool-test loops or bad response contracts
-> mini-SWE hits LimitsExceeded or no-tool/malformed-tool recovery paths
```

Capacity checks during the investigation did not support a capacity-limit
explanation. KV/SWA pressure remained low, queues were empty, and there were no
OOM/cache/no-memory markers in the validated recovery runs.

## 3. Compact reproducer

Full SWE-bench was too expensive and noisy as the first reproducer. The compact
accuracy reproducer preserved a mini-SWE message prefix immediately before the
first assistant response that mini-SWE rejected as:

```text
No tool call found in assistant response
```

The preserved case had:

- 94 OpenAI chat messages.
- mini-SWE tools: `bash`, `finish`, `editor`.
- `tool_choice=auto`.
- `parallel_tool_calls=false`.
- `temperature=1.0`.
- `top_p=0.95`.
- `max_completion_tokens=4096`.
- `chat_template_kwargs={"enable_thinking": true}`.
- `return_meta_info=true`.
- `logprobs=true`.

The reproducer converted the long trajectory problem into a narrow response
contract question:

```text
Given this exact message prefix and tool schema, does the server return exactly
one parsed tool call?
```

The skill-local artifacts for this case are:

```text
assets/mimo-prefix94/prefix_94_messages.json
assets/mimo-prefix94/request_94_prefix_openai_chat.json
assets/mimo-prefix94/replay_metadata.json
```

Use `scripts/build_miniswe_prefix_request.py` for new trajectory cuts and
`scripts/send_saved_prefix_request.py` for replay.

## 4. Localization

The investigation separated three classes of evidence:

1. Response-contract evidence from preserved-prefix replay.
2. Trajectory evidence from limited-exceed customer subsets.
3. Service-health evidence to reject server/API confounders.

Useful A/B axes were:

- MTP/EAGLE enabled vs no-MTP target-only control.
- default/full decode CUDA graph buckets vs constrained buckets.
- radix cache enabled vs disabled.
- custom all-reduce enabled vs disabled.
- `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` vs unset/disabled.
- overlap schedule enabled vs disabled.
- HIP non-greedy verifier gate enabled vs disabled.

The key discipline was to keep the request shape constant while changing one
server variable at a time. When a server shape hung or failed `/health`, that
run was classified as service-confounded rather than an accuracy proof.

## 5. Root cause framing

The cleanup note and upstream review converged on the same root-cause framing:
HIP EAGLE verification had a silent greedy fallback for non-greedy sampling.
That is a correctness bug because non-greedy requests require
distribution-preserving verification or an explicit failure, not argmax
collapse.

The upstream SGLang PR reviewed during the investigation independently framed
the same issue as:

```text
[AMD] Fix silent greedy fallback in speculative decoding verify on ROCm 
(https://github.com/sgl-project/sglang/pull/32922)
```

The immediate MiMo cleanup kept the lower-risk env-gated topk=1 Python verifier
path because the validated SWE-bench shape did not use
`--speculative-use-rejection-sampling` on either MI300X or H200.

## 6. Decisive validation

The useful validation ladder was:

| Layer | Acceptance signal |
| --- | --- |
| preserved prefix | HTTP 200 and exactly one parsed tool call under the fixed shape |
| le34 bad subset | all 34 prior limited-exceed-fail cases submit normally; `LimitsExceeded=0` |
| le38 pass subset | completed cases submit normally; `LimitsExceeded=0` |
| full SWE-bench | no terminal `LimitsExceeded`; server remains healthy; normal submitted pass/fail mix |

The final validated full-run shape used:

- MTP/EAGLE enabled.
- `SGLANG_MIMO_EAGLE_HIP_NONGREEDY_VERIFY=1`.
- `ROCM_QUICK_REDUCE_QUANTIZATION=INT8`.
- custom all-reduce disabled.
- radix cache enabled.
- default decode CUDA graph buckets.
- tokenizer worker count increased to 64.
- no `--speculative-use-rejection-sampling`.

The final full-run server stayed healthy through completion, had no fatal/OOM
or cache-capacity markers, and produced normal submitted outcomes instead of
`LimitsExceeded`.

## 7. What was not the fix

The validated fix was not:

- scheduler-level speculative bypass;
- target-only worker fallback;
- accept-trace logging;
- pyproject or packaging rewrites;
- unrelated HIP kernel/test files;
- unscored-container reruns;
- result merging or pass-rate post-processing;
- treating low KV/SWA pressure as a capacity explanation.

Those items were either diagnostics, cleanup noise, adjacent hardening, or
SWE-bench bookkeeping rather than the accuracy mechanism.

## 8. Lessons

- Preserve the exact message prefix before the bad assistant response.
- Convert long trajectory failures into a single response-contract replay.
- Keep no-tool/malformed-tool evidence separate from ordinary `Submitted - Fail`.
- Treat server stalls and API errors as confounders until a healthy replay fails.
- Do not silently accept greedy fallback for non-greedy speculative decoding.
- Validate the smallest reproducer before launching expensive SWE-bench subsets.
- Keep upstream-alignment patches separate from the immediate validated local fix
  unless they are tested under the same MiMo launch shape.
