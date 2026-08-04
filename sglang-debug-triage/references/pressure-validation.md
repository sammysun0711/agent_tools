# Native SGLang pressure validation

## Contents

1. Purpose
2. Match the historical workload
3. Approximate fixed concurrency-one rounds
4. Understand round artifacts
5. Interpret results

## 1. Purpose

Use pressure after localization to measure fix coverage, regression risk, and
server stability under relevant request overlap. Do not use a long pressure run
as a substitute for locating the first bad boundary or proving a source-level
mechanism.

The wrapper repeats SGLang's installed native serving benchmark. It does not
vendor a client, install dependencies, start a server, or rewrite native
arguments after `--`.

## 2. Match the historical workload

Record these fidelity dimensions before translating an older harness:

| Dimension | Examples |
| --- | --- |
| Protocol | `/generate`, OpenAI completion, OpenAI chat |
| Prompt source | archived prompt, random tokens, ShareGPT |
| Input/output target | fixed 8000/500 or a sampled range |
| Arrival | sequential, all queued, fixed rate, Poisson |
| Concurrency | client cap and server-observed overlap |
| Lifecycle | repeated client process or one long invocation |
| State | fresh server, warm graphs, prefix cache, prior requests |

Select the native backend matching the original endpoint. Do not call two runs
equivalent merely because their token lengths and maximum concurrency match.

## 3. Approximate fixed concurrency-one rounds

For a historical fixed 8,000-input/500-output, concurrency-one workload, use:

```bash
scripts/run_pressure_test.sh \
  --artifacts-dir /data/sglang-debug \
  --rounds 15 \
  --strict \
  --server-log /data/server.log \
  -- \
  --backend sglang \
  --base-url http://127.0.0.1:30000 \
  --dataset-name random \
  --num-prompts 1 \
  --request-rate inf \
  --max-concurrency 1 \
  --random-input-len 8000 \
  --random-output-len 500 \
  --random-range-ratio 0 \
  --seed 42
```

`--rounds` is a toolkit option before `--`. Each round launches the same native
benchmark argv and writes separate artifacts. Native benchmark options remain
unchanged after `--`.

Use `SGLANG_DEBUG_STOP_ON_FAILURE=1` to stop after the first failed round and
preserve the earliest failure without generating avoidable follow-on traffic.
Keep it at the default `0` when the objective requires a complete exposure
count despite individual request failures.

With more than one prompt per round, `--request-rate inf` queues requests
immediately while `--max-concurrency 1` limits this client to one active
request. This is not identical to a client that creates the next request only
after the prior process exits. Use separate rounds when that lifecycle matters.

## 4. Understand round artifacts

Read the aggregate `summary.json`, then inspect only failed round summaries:

```text
client/
├── round-0001/
│   ├── benchmark.jsonl
│   ├── benchmark.log
│   └── summary.json
└── round-0002/
    └── ...
```

The aggregate records requested, attempted, passed, and failed rounds. When a
server log is supplied, strict validation scans it for known fatal markers.
Keep one server log per controlled run when per-round attribution matters;
markers already present in a shared log remain evidence in later validation.

## 5. Interpret results

Report clean pressure as `0/N failures observed` with the exact command,
server lifetime, and acceptance signals. A clean run is coverage, not proof of
absence. Compare its exposure with a positive baseline and read
[initial-reproduction.md](initial-reproduction.md) for statistical limits and
race-sensitive stopping rules.

Treat a different crash, timeout, request loss, or server-log fatal marker as a
separate outcome. Do not count it as either reproduction or fix success for the
original failure contract.
