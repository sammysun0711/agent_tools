#!/usr/bin/env python3
"""
SGLang Kill Watchdog — forensic audit daemon.
Detects which user/process killed sglang servers on a shared bare-metal host.

Usage (bare-metal root only):
    # Start (run from /root/sglang_agent_detect/)
    nohup python3 sglang_watchdog.py \
        >> logs/sglang_watchdog_daemon.log 2>&1 &
    echo $! > logs/sglang_watchdog.pid

    # Stop
    kill $(cat logs/sglang_watchdog.pid)
    # or: pkill -f sglang_watchdog.py
"""

import argparse
import collections
import dataclasses
import json
import os
import pwd
import sys
import threading
import time
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# /proc reading helpers — all return safe defaults on any error
# ---------------------------------------------------------------------------

def read_pid_cmdline(pid: int) -> list:
    """Return argv list for pid, or [] on any error."""
    try:
        data = Path(f"/proc/{pid}/cmdline").read_bytes()
        parts = data.rstrip(b"\x00").split(b"\x00")
        return [p.decode(errors="replace") for p in parts if p]
    except Exception:
        return []


def read_pid_user(pid: int) -> str:
    """Return OS username for pid's real UID, or 'unknown' on any error."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Uid:"):
                uid = int(line.split()[1])
                return pwd.getpwuid(uid).pw_name
    except Exception:
        pass
    return "unknown"


def read_pid_cgroup(pid: int) -> str:
    """Return 12-char Docker container ID from cgroup, or 'bare-metal'."""
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if "/docker/" in line:
                return line.split("/docker/")[-1][:12]
    except Exception:
        pass
    return "bare-metal"


def read_pid_environ(pid: int) -> dict:
    """Return environment dict for pid, or {} on any error."""
    try:
        data = Path(f"/proc/{pid}/environ").read_bytes()
        env = {}
        for item in data.rstrip(b"\x00").split(b"\x00"):
            if b"=" in item:
                k, _, v = item.partition(b"=")
                env[k.decode(errors="replace")] = v.decode(errors="replace")
        return env
    except Exception:
        return {}


def read_pid_parent_chain(pid: int, max_depth: int = 8) -> list:
    """Walk parent PIDs and return list of {pid, comm, cmdline} dicts."""
    chain = []
    current = pid
    for _ in range(max_depth):
        try:
            status = Path(f"/proc/{current}/status").read_text()
            ppid = None
            comm = ""
            for line in status.splitlines():
                if line.startswith("PPid:"):
                    ppid = int(line.split()[1])
                elif line.startswith("Name:"):
                    comm = line.split()[1]
            cmdline = read_pid_cmdline(current)
            chain.append({"pid": current, "comm": comm, "cmdline": cmdline[:4]})  # truncated to 4 tokens to limit log size
            if ppid is None or ppid <= 1:
                break
            current = ppid
        except Exception:
            break
    return chain


def read_pid_start_time(pid: int) -> int:
    """Return process start time (clock ticks) from /proc/pid/stat, or 0."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        # comm field (in parentheses) can contain spaces and ')'; use rfind to skip it
        paren_end = stat.rfind(")")
        fields_after_comm = stat[paren_end + 2:].split()  # skip ') '
        return int(fields_after_comm[19])  # starttime is field 22 (1-indexed), index 19 after comm
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ProcSnapshot:
    """Metadata snapshot of a sglang process, taken while it is alive."""
    pid: int
    user: str
    cmdline: list
    start_time: int
    container_id: str
    parent_chain: list
    snapshot_time: float


@dataclasses.dataclass
class KillEntry:
    """A kill-command process observed by KillScanner."""
    pid: int
    user: str
    cmdline: list
    env: dict
    container_id: str
    parent_chain: list
    seen_at: float


@dataclasses.dataclass
class KillEvent:
    """A sglang process disappearance, with optional correlated suspect."""
    victim: ProcSnapshot
    event_time: float
    suspect: Optional[KillEntry]
    classification: str
    confidence: str


# ---------------------------------------------------------------------------
# KillCache — thread-safe sliding window of observed kill commands
# ---------------------------------------------------------------------------

class KillCache:
    def __init__(self, window_secs: float = 10.0):
        self._lock = threading.Lock()
        self._entries = collections.deque()
        self._window = window_secs

    def add(self, entry: KillEntry) -> None:
        with self._lock:
            self._entries.append(entry)

    def query(self, around_time: float, victim_pid: int) -> Optional[KillEntry]:
        """Return best matching KillEntry within ±2s of around_time, or None."""
        with self._lock:
            # Expire old entries
            cutoff = time.time() - self._window
            while self._entries and self._entries[0].seen_at < cutoff:
                self._entries.popleft()

            candidates = [
                e for e in self._entries
                if abs(e.seen_at - around_time) <= 2.0
            ]

        if not candidates:
            return None

        # Prefer high-confidence: victim PID appears in suspect's argv
        victim_str = str(victim_pid)
        for entry in reversed(candidates):
            if victim_str in entry.cmdline:
                return entry

        return candidates[-1]  # most recent = medium confidence


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(victim: ProcSnapshot, suspect: Optional[KillEntry]):
    """Return (classification, confidence) tuple."""
    if suspect is None:
        return "UNMATCHED", "n/a"

    victim_str = str(victim.pid)
    confidence = "high" if victim_str in suspect.cmdline else "medium"

    different_user = suspect.user != victim.user
    bare_metal_kills_container = (
        suspect.container_id == "bare-metal"
        and victim.container_id != "bare-metal"
    )
    cross_container = (
        suspect.container_id != victim.container_id
        and suspect.container_id != "bare-metal"
        and victim.container_id != "bare-metal"
    )

    if different_user or bare_metal_kills_container or cross_container:
        return "CROSS-KILL", confidence

    return "SELF-KILL", confidence


# ---------------------------------------------------------------------------
# Kill pattern detection
# ---------------------------------------------------------------------------

_KILL_COMMS = {"kill", "pkill", "killall"}


def is_kill_process(comm: str, cmdline: list) -> bool:
    """Return True if this process is a kill command."""
    if comm in _KILL_COMMS:
        return True
    if comm == "xargs" and any("kill" in arg for arg in cmdline):
        return True
    return False


def _snapshot_suspect(pid: int) -> Optional[KillEntry]:
    """Capture full forensic context for a kill-command process."""
    cmdline = read_pid_cmdline(pid)
    if not cmdline:
        return None
    return KillEntry(
        pid=pid,
        user=read_pid_user(pid),
        cmdline=cmdline,
        env=read_pid_environ(pid),
        container_id=read_pid_cgroup(pid),
        parent_chain=read_pid_parent_chain(pid),
        seen_at=time.time(),
    )


# ---------------------------------------------------------------------------
# KillScanner thread
# ---------------------------------------------------------------------------

class KillScanner(threading.Thread):
    """
    Polls /proc every 50ms for new kill-command processes.
    Uses new-PIDs-only strategy to minimize overhead:
    only inspects processes not seen in the previous scan.
    Slows to 500ms when no sglang processes are registered (adaptive).
    """

    def __init__(self, kill_cache: KillCache, sglang_registry: dict, registry_lock: threading.Lock):
        super().__init__(daemon=True, name="KillScanner")
        self._cache = kill_cache
        self._registry = sglang_registry
        self._registry_lock = registry_lock
        self._stop_event = threading.Event()
        self._known_pids: set = set()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            with self._registry_lock:
                has_sglang = len(self._registry) > 0
            interval = 0.05 if has_sglang else 0.5

            try:
                current_pids = {
                    int(p) for p in os.listdir("/proc")
                    if p.isdigit()
                }
            except Exception:
                time.sleep(interval)
                continue

            new_pids = current_pids - self._known_pids
            self._known_pids = current_pids

            for pid in new_pids:
                try:
                    comm = Path(f"/proc/{pid}/comm").read_text().strip()
                except Exception:
                    continue

                if not is_kill_process(comm, []):
                    # Quick comm check before reading full cmdline
                    if comm not in _KILL_COMMS and comm != "xargs":
                        continue

                cmdline = read_pid_cmdline(pid)
                if not is_kill_process(comm, cmdline):
                    continue

                entry = _snapshot_suspect(pid)
                if entry:
                    self._cache.add(entry)

            time.sleep(interval)


# ---------------------------------------------------------------------------
# Sglang process detection
# ---------------------------------------------------------------------------

def is_sglang_process(cmdline: list) -> bool:
    if not cmdline:
        return False
    # Match actual sglang server/worker processes only.
    # Avoid false positives from compiler include paths (-I/app/sglang/...),
    # filenames (vim sglang_server.log), and git operations on the sglang repo.
    joined = " ".join(cmdline)
    return (
        "sglang.launch_server" in joined
        or "sglang.bench_serving" in joined
        or cmdline[0].startswith("sglang::")  # worker threads: sglang::scheduler_TP0, etc.
    )


# ---------------------------------------------------------------------------
# EventWriter — formats and appends to both log files
# ---------------------------------------------------------------------------

class EventWriter:
    def __init__(self, log_path: str, jsonl_path: str):
        self._log = log_path
        self._jsonl = jsonl_path

    def write(self, event: KillEvent) -> None:
        self._write_human(event)
        self._write_jsonl(event)

    def _write_human(self, event: KillEvent) -> None:
        from datetime import datetime
        ts = datetime.fromtimestamp(event.event_time).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        v = event.victim
        lines = [
            "=" * 80,
            f"[{ts}] KILL EVENT — {event.classification} ({event.confidence} confidence)",
            f"  VICTIM   pid={v.pid}  user={v.user}  cmd={' '.join(v.cmdline[:6])}",
            f"           container={v.container_id}  started_tick={v.start_time}",
        ]
        if event.suspect:
            s = event.suspect
            st = datetime.fromtimestamp(s.seen_at).strftime("%H:%M:%S.%f")[:-3]
            parent_str = " <- ".join(
                f"{p['comm']}({p['pid']})" for p in s.parent_chain[:4]
            )
            env_keys = ["HOME", "PWD", "USER", "LOGNAME", "CLAUDE_SESSION_ID",
                        "CURSOR_SESSION_ID", "ANTHROPIC_SKILL"]
            env_str = "  ".join(
                f"{k}={s.env[k]}" for k in env_keys if k in s.env
            )
            lines += [
                f"  SUSPECT  pid={s.pid}  user={s.user}  cmd={' '.join(s.cmdline[:8])}",
                f"           container={s.container_id}  seen_at={st}",
                f"           parent: {parent_str}",
                f"           env: {env_str}",
            ]
        else:
            lines.append(
                f"  NOTE     No kill command observed within +-2s window. "
                f"Vanished at {ts}."
            )
        lines.append("=" * 80)
        with open(self._log, "a") as f:
            f.write("\n".join(lines) + "\n\n")

    def _write_jsonl(self, event: KillEvent) -> None:
        v = event.victim
        record = {
            "event_time": event.event_time,
            "classification": event.classification,
            "confidence": event.confidence,
            "victim": {
                "pid": v.pid,
                "user": v.user,
                "cmdline": v.cmdline,
                "start_time": v.start_time,
                "container_id": v.container_id,
                "parent_chain": v.parent_chain,
            },
            "suspect": None,
        }
        if event.suspect:
            s = event.suspect
            record["suspect"] = {
                "pid": s.pid,
                "user": s.user,
                "cmdline": s.cmdline,
                "env": s.env,
                "container_id": s.container_id,
                "parent_chain": s.parent_chain,
                "seen_at": s.seen_at,
            }
        with open(self._jsonl, "a") as f:
            f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# SglangWatcher thread
# ---------------------------------------------------------------------------

class SglangWatcher(threading.Thread):
    """
    Polls /proc every 500ms for sglang processes.
    Snapshots metadata on first sight. On disappearance, correlates against
    KillCache and writes a KillEvent via EventWriter.
    """

    def __init__(
        self,
        kill_cache: KillCache,
        sglang_registry: dict,
        registry_lock: threading.Lock,
        writer: EventWriter,
    ):
        super().__init__(daemon=True, name="SglangWatcher")
        self._cache = kill_cache
        self._registry = sglang_registry
        self._lock = registry_lock
        self._writer = writer
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                current_pids = {
                    int(p) for p in os.listdir("/proc")
                    if p.isdigit()
                }
            except Exception:
                time.sleep(0.5)
                continue

            # Register new sglang processes
            for pid in current_pids:
                with self._lock:
                    if pid in self._registry:
                        continue
                cmdline = read_pid_cmdline(pid)
                if not is_sglang_process(cmdline):
                    continue
                snapshot = ProcSnapshot(
                    pid=pid,
                    user=read_pid_user(pid),
                    cmdline=cmdline,
                    start_time=read_pid_start_time(pid),
                    container_id=read_pid_cgroup(pid),
                    parent_chain=read_pid_parent_chain(pid),
                    snapshot_time=time.time(),
                )
                with self._lock:
                    if pid not in self._registry:
                        self._registry[pid] = snapshot

            # Detect disappearances
            with self._lock:
                gone_pids = [p for p in self._registry if p not in current_pids]

            for pid in gone_pids:
                with self._lock:
                    victim = self._registry.pop(pid, None)
                if victim is None:
                    continue
                now = time.time()
                suspect = self._cache.query(around_time=now, victim_pid=pid)
                classification, confidence = classify(victim, suspect)
                event = KillEvent(
                    victim=victim,
                    event_time=now,
                    suspect=suspect,
                    classification=classification,
                    confidence=confidence,
                )
                self._writer.write(event)

            time.sleep(0.5)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _check_not_docker() -> None:
    """Exit with error if running inside a Docker container."""
    if Path("/.dockerenv").exists():
        print(
            "ERROR: sglang_watchdog must run on bare-metal, not inside Docker.\n"
            "       It cannot see host PIDs from inside a container.\n"
            "       Run it directly on the host as root.",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SGLang Kill Watchdog — forensic audit daemon"
    )
    parser.add_argument(
        "--log",
        default="logs/sglang_watchdog.log",
        help="Path to human-readable log file",
    )
    parser.add_argument(
        "--jsonl",
        default="logs/sglang_watchdog.jsonl",
        help="Path to JSON lines log file",
    )
    parser.add_argument(
        "--skip-docker-check",
        action="store_true",
        help="Skip Docker environment check (for testing only)",
    )
    args = parser.parse_args()

    if not args.skip_docker_check:
        _check_not_docker()

    # Touch log files to confirm they are writable at startup
    for path in (args.log, args.jsonl):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()

    print(f"[sglang_watchdog] Starting. log={args.log}  jsonl={args.jsonl}", flush=True)

    kill_cache = KillCache()
    sglang_registry: dict = {}
    registry_lock = threading.Lock()
    writer = EventWriter(args.log, args.jsonl)

    scanner = KillScanner(kill_cache, sglang_registry, registry_lock)
    watcher = SglangWatcher(kill_cache, sglang_registry, registry_lock, writer)

    scanner.start()
    watcher.start()

    print("[sglang_watchdog] Running. Ctrl-C or SIGTERM to stop.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        scanner.stop()
        watcher.stop()
        scanner.join(timeout=2)
        watcher.join(timeout=2)
        print("[sglang_watchdog] Stopped.", flush=True)


if __name__ == "__main__":
    main()
