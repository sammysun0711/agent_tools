# Initial reproduction without a snapshot

## Contents

1. Start from the available evidence
2. Capture requests without enabling cores
3. Fall back to the native crash-dump flag safely
4. Define an intermittent trial
5. Preserve concurrency and lifecycle fidelity
6. Choose attempts and stop conditions
7. Interpret clean runs
8. Escalate diagnostics deliberately

## 1. Start from the available evidence

When the only inputs are a production log, GPU core files, or an intermittent
HSA exception, preserve them before launching another workload. Record the
exact launch command, environment, model and module hashes, endpoint protocol,
request timing, observed server concurrency, and whether the fault occurred in
prefill or decode.

Define one positive reproduction signal. Prefer the earliest observable signal
available, for example a selected tensor becoming non-finite, rather than only
the final process exit. Keep different failures separate: a timeout, an HSA
exception, a sampler assertion, and a non-finite boundary are not
interchangeable outcomes.

Run `scripts/safety_preflight.sh` before starting a server. Keep core capture
off while obtaining a request snapshot unless cores are an explicit objective.

## 2. Capture requests without enabling cores

Some SGLang versions couple the native `--crash-dump-folder` initialization to
CUDA coredump environment defaults. Prefer runtime configuration after the
server is ready. Launch the server with diagnostic crash hooks disabled:

```bash
SGLANG_PYSPY_DUMP_BEFORE_CRASH=0 \
SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0 \
CUDA_ENABLE_COREDUMP_ON_EXCEPTION=0 \
CUDA_ENABLE_USER_TRIGGERED_COREDUMP=0 \
HSA_COREDUMP=0 \
HOST_COREDUMP=0 \
scripts/launch_debug_server.sh \
  --artifacts-dir /data/sglang-debug \
  --run-id initial-repro \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

After readiness and before sending the reproduction workload, preview and then
apply runtime request capture:

```bash
python3 scripts/configure_request_capture.py \
  --endpoint http://127.0.0.1:30000 \
  --crash-dump-dir /data/sglang-debug/initial-repro/crash_snapshot/captured \
  --completed-dump-dir /data/sglang-debug/initial-repro/crash_snapshot/completed \
  --completed-dump-threshold 1 \
  --receipt /data/sglang-debug/initial-repro/server/request-capture.json \
  --dry-run
```

Remove `--dry-run` after checking the server-side paths. The completed-request
directory preserves successful requests in batches of the configured
threshold. The crash directory preserves recent finished requests and any
unfinished request when SGLang's crash handler runs.

Both forms contain raw prompts and may contain completions. Restrict access,
budget storage, and follow the applicable data-retention policy. The toolkit's
reference/hash-only snapshot policy applies after a snapshot exists; it does
not redact the snapshot SGLang initially writes.

Runtime configuration is best effort. A crash before readiness, `SIGKILL`,
power loss, a stuck kernel path, an unwritable server-side directory, or a
failure that bypasses the tokenizer crash handler may produce no snapshot.

## 3. Fall back to the native crash-dump flag safely

If the installed SGLang does not support `/configure_logging`, pass
`--crash-dump-folder` as a native server argument after `--`. Preserve the six
diagnostic environment values from the previous section. They prevent request
capture from implicitly becoming py-spy, CUDA, HSA, or host-core capture.

Confirm the installed behavior before relying on this fallback. In particular,
search the installed `ServerArgs._handle_crash_dump_env()` and crash handler for
automatically enabled diagnostics and wait intervals.

Once a pickle exists, inspect it without importing Torch or SGLang:

```bash
python3 -S scripts/inspect_crash_dump.py --snapshot /data/crash_dump.pkl
```

Do not copy the snapshot into a second artifact tree unless
`--copy-snapshot` is explicitly required.

## 4. Define an intermittent trial

Define the trial unit before counting passes or failures. A trial may be one
request, one native benchmark invocation, or one fresh-server lifetime. Record:

- Server cold/warm state and graph-capture state.
- Prompt, token, sampling-seed, and request hashes.
- Client endpoint and protocol.
- Client concurrency and server-observed running-request count.
- Request order, arrival timing, cache state, and cancellation behavior.
- Exact positive signal and any different failure mode.

Do not combine unlike trials into one success ratio.

## 5. Preserve concurrency and lifecycle fidelity

Client concurrency one means only that the selected client permits one
in-flight request. It does not prove that the server sees one running request.
Other clients, a disconnected prior request, retries, or scheduler cleanup can
produce overlap. Preserve server metrics and request IDs around the fault.

Match the original endpoint protocol where possible. `/generate`, OpenAI
completions, and OpenAI chat may tokenize, template, and stream differently.
Also preserve whether requests were queued together, sent with a Poisson arrival
rate, or issued only after the preceding response finished.

## 6. Choose attempts and stop conditions

For localization, use staged exposure such as 1, 3, 10, then 30 identical
trials. Stop at the first defined positive signal and preserve the run before
adding instrumentation. Escalate only when the preceding stage stayed healthy
and the node remains safe.

For fix validation, first estimate the baseline failure probability under the
same trial definition. If the baseline probability is `p`, the probability of
observing at least one failure in `n` independent trials is:

```text
1 - (1 - p)^n
```

For example, a 10% baseline failure rate needs 29 independent trials for at
least a 95% chance of observing one failure. Real scheduling races may violate
the independence assumption, so also reproduce across fresh server lifetimes
and relevant load states.

## 7. Interpret clean runs

Report `0/N failures observed under configuration X`, not `bug absent` or
`fixed`. Under independent identical trials, zero failures give an approximate
95% upper failure-rate bound of `3/N`. Zero failures in 15 trials therefore
still permits a failure probability near 20%; the exact one-sided bound is
about 18%.

A clean result can mean:

- The bug is fixed.
- The trigger did not occur.
- The client or scheduling state differs from production.
- Instrumentation perturbed a race.
- The acceptance signal watched a different failure mode.

Use a positive baseline, a one-component A/B, and an exact patched run to
distinguish these explanations.

## 8. Escalate diagnostics deliberately

Use finite probes after obtaining a state-faithful request. Enable GPU cores
only for a planned capture with a storage budget. Host-core capture belongs to
the dedicated privileged workflow in
[rocm-core-capture.md](rocm-core-capture.md), not generic request capture. Never
enable broad kernel API dumping, GPU management queries, ROCgdb, reset, or
reboot merely because staged trials remained clean.
