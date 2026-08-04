---
name: sglang-debug-triage
description: Reusable, agent-neutral toolkit and evidence-driven workflow for diagnosing and reproducing SGLang inference failures, including production-log or core-only incidents, intermittent process crashes, paired Linux/ROCm GPU core capture, device-side assertions, NaN or Inf propagation, archived-request replay, CUDA Graph-dependent failures, and AITER custom all-reduce divergence from RCCL or NCCL. Use when capturing the first replayable request snapshot, locating the first invalid tensor boundary, collecting or analyzing ROCm cores, building a minimal collective reproducer, running a native SGLang pressure benchmark, or validating a source-level fix. Provides a generic SGLang workflow, optional AITER specialization, and a Qwen3.5 case study.
---

# SGLang Debug Triage

Use this toolkit to move from a downstream crash symptom to an evidence-backed
producer boundary and, when possible, a source-level mechanism. Keep scripts,
artifacts, and conclusions portable across agent harnesses and human workflows.

## Route first

```text
Unhealthy node or uncertain ownership  -> safety preflight; stop on D-state
Production log/core but no snapshot    -> initial reproduction and request capture
Trusted crash snapshot                 -> inspect, replay, then finite probes
NaN, sampler assertion, graph-only bug -> CUDA Graph boundary localization
AITER-versus-RCCL boundary difference  -> AITER request capture and component A/B
Planned new GPU/host core capture      -> dedicated ROCm core-capture workflow
Existing host/GPU core files           -> offline core analysis
Fix needs repeated load coverage       -> native SGLang pressure benchmark
Confirmed Qwen3.5 TP8 incident         -> Qwen3.5 case study
```

Read [initial-reproduction.md](references/initial-reproduction.md) when the
starting evidence is only a production log, an intermittent HSA fault, or core
files without a replayable request snapshot.

## Start safely

1. Inspect repository and node ownership before changing state.
2. Run process-only preflight before launching a GPU workload:

   ```bash
   scripts/safety_preflight.sh --artifacts-dir ./artifacts
   ```

3. Keep `HSA_COREDUMP=0` and `HOST_COREDUMP=0` unless core capture is an
   explicit objective.
4. Never run ROCgdb, ROCm management utilities, GPU reset, package installation,
   or reboot as an implicit triage step.
5. Run `--help` and `--dry-run` before a launch, benchmark, build, or
   offline-debugger command.
6. Stop only a process group created by the current tool.

Read [safety-and-node-recovery.md](references/safety-and-node-recovery.md)
before core capture, node recovery, or work on an unhealthy ROCm node.

## Avoid common mistakes

- Never enable unfiltered level-10 kernel API dumping during graph capture.
- Never arm finite probes while decode graphs are being captured.
- Never run competing repro servers without the workload lock.
- Never restart before owned processes exit and GPU memory is released.
- Never call a downstream GPU core or sampler assertion the source root cause.
- Never leave a run-specific host core pattern active after its owned server exits.
- Never treat zero failures in a small pressure run as proof of absence or fix.
- Never use an untracked external server as evidence that an owned server died.

Read [investigation-workflow.md](references/investigation-workflow.md) for the
generic evidence sequence. Read only the additional references routed by the
selected branch.

## Follow the investigation sequence

1. Define the exact failure and acceptance signals.
2. Preserve logs, commands, versions, snapshots, and module hashes.
3. Capture a replayable request safely when no snapshot exists yet.
4. Inspect the trusted snapshot without importing the GPU stack.
5. Replay the smallest state-faithful request sequence.
6. Probe backward to the first non-finite or mismatching boundary.
7. Change one component selector at a time for A/B localization.
8. Capture per-rank inputs and execution context after localization.
9. Build a minimal reproducer without discarding relevant scheduling/lifetime
   conditions.
10. Correlate the runtime dispatch with installed source and upstream history.
11. Validate the exact fix at request, component, graph, pressure, accuracy, and
    performance levels as appropriate.
12. Report confirmed, disproved, and unproven claims separately.

Do not call a downstream assertion the root cause. Distinguish symptom,
immediate trigger, first observed producer boundary, and source mechanism.

## Capture a request snapshot safely

For an already-ready server launched with crash diagnostics disabled, configure
request capture through the runtime endpoint:

```bash
python3 scripts/configure_request_capture.py \
  --endpoint http://127.0.0.1:30000 \
  --crash-dump-dir /data/artifacts/run-id/crash_snapshot/captured \
  --completed-dump-dir /data/artifacts/run-id/crash_snapshot/completed \
  --completed-dump-threshold 1 \
  --receipt /data/artifacts/run-id/server/request-capture.json
```

This avoids the CUDA coredump environment side effects of initializing
`--crash-dump-folder` in affected SGLang versions. Request snapshots can
contain raw prompts and completions. Read
[initial-reproduction.md](references/initial-reproduction.md) before enabling
capture or interpreting a clean intermittent run.

## Inspect and replay snapshots

Inspect only trusted pickle files:

```bash
python3 -S scripts/inspect_crash_dump.py \
  --snapshot /data/crash_dump.pkl
```

Launch and replay with tool parameters before `--` and native SGLang server
arguments after it:

```bash
scripts/run_request_repro.sh \
  --snapshot /data/crash_dump.pkl \
  --attempts 10 \
  --request-index 1 \
  --endpoint http://127.0.0.1:30000 \
  --artifacts-dir ./artifacts \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

Default to snapshot path/hash metadata. Add `--copy-snapshot` only when a
portable copy is required and prompt privacy/storage are acceptable.

## Localize CUDA Graph corruption

Use repeated `--finite-probe` selectors on the request reproducer. Select
exact positional inputs such as `module.path:input0` when module arguments
have different meanings.

Read [cuda-graph-probes.md](references/cuda-graph-probes.md) before changing
probe arming, synchronization, or tensor capture. Keep probes logically
disarmed during graph capture and arm only after capture synchronization.

## Investigate AITER custom all-reduce

Read [aiter-custom-allreduce.md](references/aiter-custom-allreduce.md). Use:

- `scripts/aiter/run_request_capture.sh` for the faithful request-level
  positive reproducer or negative/fixed A/B.
- `scripts/aiter/run_allreduce_repro.sh` for eager/CUDA Graph comparisons
  against RCCL with captured or synthetic inputs.
- `scripts/aiter/build_aiter_with_patch.sh` for an isolated source-patch build.

Never infer that AITER is clean solely because static captured inputs pass.
Real-model buffer reuse and cross-rank scheduling may be required.

## Run pressure coverage

Run pressure against an already-running endpoint with SGLang's native serving
benchmark:

```bash
scripts/run_pressure_test.sh --artifacts-dir ./artifacts -- \
  --backend sglang-oai-chat \
  --base-url http://127.0.0.1:30000 \
  --dataset-name random \
  --num-prompts 1000 \
  --request-rate 4 \
  --max-concurrency 64 \
  --random-input-len 8000 \
  --random-output-len 500
```

Do not vendor an external pressure harness. Let this wrapper detect the
available native SGLang benchmark entry point, preserve native arguments, and
write standard artifacts. Treat pressure as fix coverage, not initial root
cause localization. Add `--rounds N` before `--` to repeat the unchanged native
command. Read [pressure-validation.md](references/pressure-validation.md) before
claiming equivalence with a historical client or interpreting a clean run.

## Capture and analyze ROCm cores

Read [rocm-core-capture.md](references/rocm-core-capture.md) before collecting
a new GPU or host core. Preview the dedicated supervised launcher:

```bash
HSA_COREDUMP=1 HOST_COREDUMP=1 \
scripts/core/launch_rocm_core_capture.sh \
  --artifacts-dir ./artifacts \
  --dry-run \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

This is the only toolkit launcher permitted to modify `kernel.core_pattern`.
It never analyzes cores automatically. After the capture finishes, inspect
fully written existing artifacts offline:

```bash
scripts/offline/analyze_rocm_coredump.sh \
  --core-dir /data/core-run/core_dump/gpu \
  --host-core-dir /data/core-run/core_dump/host \
  --executable /usr/bin/python3 \
  --output-dir /data/core-run/core_dump/analysis \
  --dry-run
```

The offline analyzer does not modify `kernel.core_pattern`.

## Consume artifacts

Read `summary.json` first and `manifest.json` second. Load large logs,
tensors, snapshots, or cores only when the manifest shows they are needed.
Read [artifact-schema.md](references/artifact-schema.md) for status values,
redaction, snapshot policy, tensor metadata, and hashing.

Use [cli-contract.md](references/cli-contract.md) for option placement, stable
environment variables, exit codes, and dry-run semantics. Use
[agent-harness-integration.md](references/agent-harness-integration.md) when
integrating with an automated harness.

Prefer bundled toolkit commands for new work. Treat repository-local debug
scripts as legacy unless reproducing their exact historical client, launch, or
artifact behavior is part of the experiment. Do not silently mix artifacts or
process ownership between the two paths.

## Reuse the Qwen3.5 evidence

Read [qwen35-case-study.md](references/qwen35-case-study.md) for the confirmed
chain from PyTorch sampler assertion to AITER one-stage custom-all-reduce and
the missing `end_sync` fix. Treat its request index, call index, tensor width,
TP size, graph profile, and selectors as case-specific values, not defaults for
another model.
