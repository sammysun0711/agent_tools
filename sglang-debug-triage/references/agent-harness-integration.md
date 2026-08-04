# Agent harness integration

The toolkit is agent-neutral. `SKILL.md` is the canonical workflow entry point;
`agents/openai.yaml` is optional adapter metadata and is not required to run any
command.

## Discovery

An agent or engineer needs only:

- A shell capable of running Bash and Python.
- The toolkit directory path.
- SGLang/Torch/AITER only for commands that exercise those components.
- `curl`, `flock`, and standard Linux process/filesystem tools for launch flows.
- ROCgdb/roccoremerge only for explicit offline core analysis.

Resolve scripts relative to the toolkit root. Do not assume a specific current
working directory, model path, artifact root, or snapshot path.

## Invocation

Call `--help` before composing an unfamiliar command. Put toolkit parameters
before `--` and native SGLang parameters after it. Avoid shell strings that
require `eval`; pass every argument as a separate argv element.

Run `--dry-run` before any launcher, pressure benchmark, patched build, or
offline debugger command. A harness must not interpret dry-run success as
workload success.

## Output handling

- Treat stdout as concise progress and machine-readable event output where
  documented.
- Treat stderr as diagnostics.
- Preserve the process exit code.
- Read `<run>/summary.json` first.
- Read `<run>/manifest.json` second and load only necessary artifacts.
- Stream JSONL line by line; do not assume one JSON object for the whole file.
- Never infer pressure success only from exit code when `summary.json` reports
  failed or incomplete requests.

## Safety policy for autonomous agents

Require explicit user/operator intent before enabling `HSA_COREDUMP=1` or
`HOST_COREDUMP=1`, running an actual pressure workload, building native code,
or invoking ROCgdb. Treat host-core capture as authority for the dedicated
supervised transaction only, not for arbitrary sysctl changes. Never broaden
that intent into GPU reset, reboot, package installation, production deployment,
or modification of an installed SGLang/AITER tree.

Stop when preflight reports a `D`-state task, another SGLang workload, an unsafe
GPU tool, insufficient storage, or a held workload lock. Report the exact
condition instead of retrying GPU-management commands.

## Suggested harness flow

```text
read SKILL.md
-> choose initial capture, generic replay, CUDA Graph, AITER, Qwen case,
   pressure, core capture, or offline-core path
-> read only the routed references
-> run --help and --dry-run
-> obtain authority for a real workload when needed
-> execute one controlled experiment
-> read summary.json and manifest.json
-> update the evidence/confidence report
```

Do not launch multiple independent experiments concurrently on the same GPU
node. The artifact lock is a final guard, not a scheduling mechanism.
