# Investigation workflow

## Contents

1. Establish the failure contract
2. Preserve evidence safely
3. Obtain a snapshot when none exists
4. Reproduce from a snapshot
5. Localize the first invalid boundary
6. Perform component A/B tests
7. Capture component inputs
8. Build a minimal reproducer
9. Correlate source and history
10. Validate the exact fix
11. Report evidence and confidence

## 1. Establish the failure contract

Define one observable acceptance signal before changing anything. Examples:

- A process exits with a device assertion.
- A selected module input becomes non-finite.
- A collective differs from an RCCL/NCCL reference.
- A repeated request completes without a non-finite capture after a fix.

Separate four levels of diagnosis:

```text
user-visible symptom
-> immediate crash trigger
-> first observed bad-value producer boundary
-> source-level mechanism
```

Do not label a boundary as a source root cause until a source-level A/B or
equivalent evidence proves the mechanism.

## 2. Preserve evidence safely

Run `scripts/safety_preflight.sh` before launching a new GPU workload. Preserve
existing logs, request snapshots, command lines, module hashes, and version
information. Do not enable core capture by default. Do not run ROCgdb or GPU
management commands during ordinary triage.

Inspect only trusted pickle snapshots:

```bash
python3 -S scripts/inspect_crash_dump.py --snapshot /data/crash_dump.pkl
```

The inert unpickler avoids importing Torch/SGLang classes, but pickle is still
not a safe interchange format for untrusted input.

## 3. Obtain a snapshot when none exists

When the starting evidence is only a production log, an HSA fault, or core
files, read [initial-reproduction.md](initial-reproduction.md). Configure
request capture after server readiness with
`scripts/configure_request_capture.py` and disable unrelated crash diagnostics.
Do not assume that `--crash-dump-folder` is request-only without checking the
installed SGLang initialization path.

## 4. Reproduce from a snapshot

Start a fresh server, replay the smallest archived external request range, and
record prompt/token hashes rather than raw content. Preserve the full request
order only when previous requests may create cache, allocator, or scheduler
state.

Do not require an identical failing output token position unless every RNG
source and request seed is preserved. For corruption triage, request
completion, boundary finiteness, and server health are stronger acceptance
signals than exact sampled token identity.

## 5. Localize the first invalid boundary

Probe backward from the crash trigger:

```text
sampler -> gathered logits -> local LM head -> decoder output
-> layer output -> residual/normalization input -> collective output
```

Use a binary-search strategy over model boundaries. Probe exact tuple fields or
positional inputs when a module has multiple semantic tensors. Keep each run's
selector, request hash, server version, and result together.

Read [cuda-graph-probes.md](cuda-graph-probes.md) before inserting probes into
a captured decode graph.

## 6. Perform component A/B tests

Change one component selector at a time while preserving the request, graph
mode, model, rank topology, and diagnostic boundary. Useful comparisons include:

- Custom all-reduce versus RCCL/NCCL.
- New versus legacy collective kernel.
- Eager versus CUDA Graph execution.
- Installed versus isolated patched module.
- Sanitizer disabled versus enabled, only to distinguish containment from fix.

An A/B that removes corruption localizes a component. It does not by itself
identify the broken line inside that component.

## 7. Capture component inputs

Capture per-rank tensor metadata and values only after the failing component is
localized. Record shape, dtype, rank, call index, graph context, registered
buffer state, finite counts, and source request hash.

Avoid adding a device copy immediately beside a suspected asynchronous race;
the copy may change scheduling enough to suppress it. If exact failing inputs
cannot be captured without perturbation, preserve the preceding clean replay
and label the replay offset explicitly.

## 8. Build a minimal reproducer

Remove the model only after preserving the conditions that may matter:

- Rank count and rank-local inputs.
- Kernel selector and registered-buffer mode.
- Number of captured graphs and calls per graph.
- Buffer reuse immediately after the collective.
- Cross-rank skew and stream ordering.

A standalone reproducer that passes proves only that its included conditions
are insufficient. It does not disprove a bug that requires real graph-pool
reuse or model scheduling.

## 9. Correlate source and history

Map the selected runtime path to source dispatch conditions. Compare the exact
installed commit against upstream fixes, including fixes absent from a newer
date-based vendor branch. Confirm the loaded shared-object path and SHA-256 so
an apparent fixed run cannot silently use an old module.

## 10. Validate the exact fix

Use an isolated source copy and the smallest source change matching the
mechanism. Validate in layers:

1. Positive request reproducer fails or captures before the fix.
2. Component-level negative A/B removes the failure.
3. Exact patched component passes the same request attempts.
4. Standalone eager and graph comparisons pass against RCCL/NCCL.
5. Native SGLang benchmark pressure passes with no crash/non-finite markers.
6. Normal accuracy and performance suites pass before production rollout.

## 11. Report evidence and confidence

Report confirmed, disproved, and still-unproven claims separately. Include the
exact commands, run IDs, request hashes, module hashes, and acceptance counts.
Call mitigations mitigations: a sampler sanitizer may prevent a final assert
while leaving corrupted decoder state untouched.
