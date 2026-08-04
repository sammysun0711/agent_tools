# Qwen3.5 TP8 AITER custom-all-reduce case study

## Contents

1. Outcome
2. Failure chain
3. Localization
4. Stable reproducer and capture
5. Why the standalone reproducer passed
6. Root cause
7. Decisive validation
8. Lessons
9. Legacy-to-toolkit routing

## 1. Outcome

The Qwen3.5 TP8 NaN was caused by a missing cross-rank exit barrier in AITER's
new `cross_device_reduce_1stage` custom-all-reduce kernel. The installed vendor
branch at `ea051b03b8655a175eba223f380e5955d43470a0` did not contain upstream
AITER commit `3895df5ba684bee7792ffed048565afa47e60856`:

```text
Fix: add missing end_sync in cross_device_reduce_1stage (#3514)
```

The exact fix is:

```diff
@@ cross_device_reduce_1stage(...)
         buf = next_buf;
     }
+    end_sync<ngpus, true>(sg, self_sg, rank);
 }
```

## 2. Failure chain

The GPU core was downstream evidence, not a random hardware instruction fault:

```text
AITER custom all-reduce emits non-finite layer-1 attention data
-> decoder and LM head propagate it
-> sampling probability contains NaN/Inf or a negative value
-> PyTorch multinomial validity assertion executes s_trap 2
-> HSA reports an exception and workers abort
```

The assertion string recovered from the dispatched PyTorch kernel was:

```text
probability tensor contains either `inf`, `nan` or element < 0
```

## 3. Localization

CUDA Graph-safe probes moved the first observed non-finite value backward:

```text
model.layers.1.linear_attn output                    finite in 10/10 replays
AITER plain custom-all-reduce call 2                 selected component
model.layers.1.post_attention_layernorm:input0       non-finite
```

Disabling AITER AR while preserving the exact boundary made 20/20 archived
requests remain finite. This localized the producer component before its
internal source mechanism was known.

An earlier apparent startup-warmup trigger was a probe artifact: a finite
assertion active during graph capture inspected synthetic uninitialized
buffers and surfaced asynchronously at the next warmup synchronization.

## 4. Stable reproducer and capture

The stable request used:

- TP world size: 8.
- Archived request index: 1.
- Prompt token count: 9,962.
- Requested output tokens: 460.
- Target custom-AR call: 2.
- Tensor: BF16 `(1, 4096)`, 8 KiB per rank.
- Trigger: `model.layers.1.post_attention_layernorm:input0`.
- `use_new=true`, graph-registered input, `open_fp8_quant=false`.

Attempt 1 of the positive run stopped after 60 generated tokens. All eight
rank-local inputs were finite and all eight observed outputs contained
4,096/4,096 NaNs. The non-invasive extractor preserved the preceding clean
same-token input set because an exact copy beside the collective changed timing
and suppressed the race.

## 5. Why the standalone reproducer passed

The captured per-rank set passed:

- 20 eager AITER-versus-RCCL comparisons.
- 1,000 single-call CUDA Graph replays.
- 20 captured graphs with 120 calls per graph and 1,000 replays.

This rejected input values, basic shape, and registration-count pressure as
sufficient causes. It did not reproduce real-model graph-pool buffer reuse and
cross-rank scheduling immediately after a rank exited the collective.

## 6. Root cause

The 8 KiB TP8 operation selected the new one-stage kernel. That kernel performed
`start_sync` but returned without `end_sync`. A fast rank could continue and
reuse its graph-pool input slot while a slower peer was still reading that slot
through IPC. The slower peer then reduced partially overwritten data and could
produce NaN/Inf.

CUDA stream ordering on one rank does not prove that a remote rank has finished
its IPC reads. A cross-rank exit barrier is required before local storage reuse.

## 7. Decisive validation

| Experiment | Attempts/output | Capture | Result |
| --- | --- | ---: | --- |
| Installed new one-stage kernel | Failed attempt 1 at 60/460 | 8 ranks | Positive reproduction |
| Force legacy `use_new=false` | 10/10, 4,600/4,600 tokens | 0 | Clean mitigation A/B |
| Add only upstream `end_sync` | 10/10, 4,600/4,600 tokens | 0 | Exact fix clean |

The isolated patched module also passed 20 eager and 1,000 CUDA Graph
comparisons against RCCL. The installed AITER tree and SGLang tree were not
modified during validation.

The proper production action is to cherry-pick upstream commit
`3895df5ba684bee7792ffed048565afa47e60856` onto the exact vendor branch and
rebuild `module_custom_all_reduce.so`, or upgrade to an AITER release containing
the fix after running the same acceptance matrix. For immediate mitigation,
route the call through the legacy kernel or RCCL and measure the performance
cost.

## 8. Lessons

- Treat a device assertion/core dump as the final trigger until upstream value
  provenance is established.
- Keep CUDA Graph probes disarmed during capture.
- Distinguish component localization from internal source root cause.
- Expect timing-sensitive races to disappear when diagnostic copies are added.
- Do not conclude that a component is clean because static captured inputs pass.
- Confirm the loaded patched shared object by path and SHA-256 on every worker.
- Validate an exact one-line correctness fix before bundling unrelated changes.
- Keep core capture and unfiltered tensor dumping off during repeated tests.

## 9. Legacy-to-toolkit routing

In the original `qwen3.5-core-dump-investigate` workspace, `repro/` records the
historical incident workflow. Preserve it for exact command reconstruction and
comparison with archived artifacts. Use the reusable toolkit for new work:

| Historical path | Toolkit path for new work |
| --- | --- |
| `repro/run_repro.sh` | `scripts/launch_debug_server.sh` plus `scripts/run_pressure_test.sh` |
| `repro/launch_server_debug.sh` | `scripts/launch_debug_server.sh`, or `scripts/core/launch_rocm_core_capture.sh` for explicit cores |
| `repro/analyze_coredump.sh` | `scripts/offline/analyze_rocm_coredump.sh` |
| `repro/run_aiter_allreduce_request_repro.sh` | `scripts/aiter/run_request_capture.sh` |
| `repro/run_aiter_allreduce_nan_repro.sh` | `scripts/aiter/run_allreduce_repro.sh` |

Do not mix server ownership, locks, or artifact roots across historical and
toolkit commands in one experiment. The native pressure benchmark approximates
the old concurrency client only when its protocol, prompt generation, arrival,
and lifecycle differences are recorded.
