# agent_tools

A collection of reusable forensic and operational tools for collaboration with automated agent pipelines (Claude Code, Cursor, benchmark suites etc.)

## Tools

| Tool | Purpose |
|------|---------|
| [`sglang_watchdog`](sglang_watchdog/) | Forensic daemon — detects and logs which user/container/process killed an sglang server |

## Requirements

- Linux bare-metal host (tools read `/proc` directly; do **not** run inside Docker)
- Python 3.8+, stdlib only — no external dependencies
