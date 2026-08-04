# AITER custom all-reduce investigation

## Contents

1. Entry criteria
2. Request-level localization and capture
3. Standalone AITER-versus-RCCL comparison
4. Component and source A/B tests
5. Fix validation
6. Interpretation boundaries

## 1. Entry criteria

Use this path only after generic boundary probes show corruption across an
AITER custom-all-reduce boundary or a communicator A/B removes the failure.
Preserve the model, rank topology, CUDA Graph mode, archived request, and exact
downstream probe while changing the communicator.

## 2. Request-level localization and capture

Derive, do not guess:

- The zero-based plain custom-all-reduce call index within one graph.
- Expected last dimension and dtype.
- Exact downstream module input that first observes non-finite data.
- Rank count and whether the input is graph-registered.

Run the capture with explicit parameters:

```bash
scripts/aiter/run_request_capture.sh \
  --snapshot /data/crash_dump.pkl \
  --attempts 10 \
  --request-index 1 \
  --endpoint http://127.0.0.1:30000 \
  --world-size 8 \
  --target-call 2 \
  --failure-trigger model.layers.1.post_attention_layernorm:input0 \
  --tensor-width 4096 \
  --artifacts-dir ./artifacts \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

The command defines success according to `--expect-capture`: `1` means the
expected non-finite event was captured on every rank; `0` is a negative/fixed
A/B and requires no capture.

## 3. Standalone AITER-versus-RCCL comparison

Use captured per-rank tensors:

```bash
scripts/aiter/run_allreduce_repro.sh \
  --input-dir ./artifacts/<capture-run>/tensors \
  --world-size 8 \
  --profile minimal \
  --mode both \
  --eager-iterations 20 \
  --iterations 1000 \
  --artifacts-dir ./artifacts
```

Use `--profile qwen-graph` only when the model topology justifies its defaults
of 20 graphs and 120 calls per graph. For other models, pass `--graphs` and
`--calls-per-graph` explicitly.

The implementation loads only trusted tensor files, computes an RCCL reference
sum, and compares every AITER eager/graph result for finiteness and tolerance.

## 4. Component and source A/B tests

Useful A/Bs include:

- Force `use_new=0` while preserving the same request and boundary.
- Disable AITER custom all-reduce and fall back to RCCL.
- Inject one isolated patched `module_custom_all_reduce.so` and record its hash.
- Keep sanitizer behavior constant; a sampler sanitizer is not a collective fix.

Build a patch without changing the installed tree:

```bash
scripts/aiter/build_aiter_with_patch.sh \
  --source-dir /opt/aiter \
  --output-dir ./artifacts/aiter-patched \
  --dry-run
```

Then pass the built `jit/` directory to `run_request_capture.sh` with
`--aiter-module-dir` and use `--expect-capture 0`.

## 5. Fix validation

Require all of the following:

1. The unpatched positive request capture remains reproducible.
2. The isolated exact patch completes the chosen request attempts with no
   capture and the requested output length.
3. Every worker logs the patched module path and SHA-256.
4. Eager AITER-versus-RCCL comparisons pass.
5. CUDA Graph comparisons pass under relevant graph/call pressure.
6. Native SGLang pressure benchmarking passes with no crash or non-finite
   server marker.
7. Production accuracy and performance tests remain clean.

## 6. Interpretation boundaries

Captured finite inputs that pass standalone comparison do not exonerate AITER.
They show only that the values and simplified graph schedule are insufficient.
Lifetime races may require real-model allocation reuse after a fast rank exits.

Do not combine unrelated cleanup with the emergency correctness patch. A small
source A/B has stronger causal value and lower rollout risk.
