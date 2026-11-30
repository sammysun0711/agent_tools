# agent_tools

A collection of reusable forensic and operational tools for collaboration with automated agent pipelines (Claude Code, Cursor, benchmark suites etc.)

## Tools

| Tool | Purpose |
|------|---------|
| [`sglang-watchdog`](sglang-watchdog/) | Forensic daemon — detects and logs which user/container/process killed an sglang server |
| [`sglang-debug-triage`](sglang-debug-triage/) | Agent-neutral workflow and CLI toolkit for SGLang crash, NaN, CUDA Graph, core-dump, pressure, and AITER collective triage |
| [`agent-accuracy-debug`](agent-accuracy-debug/) | Reusable workflow and deterministic prefix-replay tools for agent accuracy regressions, including no-tool or malformed-tool responses, budget-limit behavior, and serving-configuration A/B |
| [`aiter-gemm-tuning`](aiter-gemm-tuning/SKILL.md) | Tune and verify AITER dense GEMM dispatch on AMD GPUs, including unscaled BF16 and quantized FP8 operators |

## Requirements

- Run host forensic tools that inspect `/proc` directly on a Linux bare-metal host.
- Python 3.8+ for the portable forensic helpers
- Installed SGLang, Torch, AITER, ROCm, or ROCgdb only for the corresponding optional workload/analysis commands
