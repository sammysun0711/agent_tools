# sglang-watchdog

Forensic audit daemon for shared bare-metal GPU servers. Detects and logs which
user, container, or automated pipeline killed an sglang inference server.

## Problem

On shared hosts where all users have root and Docker containers run with `--pid=host`,
a `pkill -f sglang.launch_server` in one container kills servers in every other
container. This tool captures the perpetrator's process metadata (user, cmdline,
env vars, parent chain, container ID) at the moment the kill occurs.

## Requirements

- Must run on **bare-metal** (not inside Docker — it needs host PID visibility)
- Root access
- Python 3.8+, stdlib only

## Files

```
sglang-watchdog/
├── sglang-watchdog.py        # daemon (single file, no deps)
├── start-sglang-watchdog.sh  # start helper
├── stop-sglang-watchdog.sh   # stop helper
├── logs/                     # created automatically on first run
│   ├── sglang_watchdog.log         # human-readable kill events
│   ├── sglang_watchdog.jsonl       # machine-readable kill events (one JSON per line)
│   └── sglang_watchdog_daemon.log  # daemon stdout/stderr
└── tests/
    └── test_watchdog.py      # unit tests
```

## Usage

Run from the `sglang-watchdog/` directory:

```bash
# Start
bash start-sglang-watchdog.sh

# Stop
bash stop-sglang-watchdog.sh
```

Or manually:

```bash
nohup python3 sglang-watchdog.py >> logs/sglang_watchdog_daemon.log 2>&1 &
echo $! > logs/sglang_watchdog.pid

kill $(cat logs/sglang_watchdog.pid)
```

Custom log paths:

```bash
python3 sglang-watchdog.py --log /path/to/watchdog.log --jsonl /path/to/watchdog.jsonl
```

## What It Captures

For every sglang process that disappears, the watchdog logs:

**Victim** (the killed sglang process)
- PID, OS user, full cmdline, container ID, process start time, parent chain

**Suspect** (the kill command observed within ±2s, if any)
- PID, OS user, full cmdline, container ID, parent chain
- Environment variables: `USER`, `HOME`, `PWD`, `CLAUDE_SESSION_ID`, `CURSOR_SESSION_ID`, `ANTHROPIC_SKILL`

## Classifications

| Classification | Meaning |
|---------------|---------|
| `CROSS-KILL` | Different user, different container, or bare-metal process killing a containerized server |
| `SELF-KILL` | Same user, same container — intentional self-cleanup |
| `UNMATCHED` | No kill command observed in the ±2s window (SIGKILL, OOM, crash, or polling gap) |

Confidence is `high` when the victim PID appears in the suspect's argv, `medium` when matched by timing only.

## Querying the JSONL Log

```bash
# All CROSS-KILL events
jq 'select(.classification=="CROSS-KILL")' logs/sglang_watchdog.jsonl

# Suspect details for a specific event
jq 'select(.classification=="CROSS-KILL") | {time: .event_time, suspect: .suspect.cmdline, container: .suspect.container_id}' logs/sglang_watchdog.jsonl

# Count by classification
jq -r '.classification' logs/sglang_watchdog.jsonl | sort | uniq -c
```

## Running Tests

```bash
python3 -m pytest tests/test_watchdog.py -v
```
