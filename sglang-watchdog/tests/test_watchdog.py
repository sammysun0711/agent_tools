"""Tests for the sglang-watchdog proc helpers and data classes."""
import importlib.util
import json as json_mod
import os
import subprocess
import sys
import time
import threading
from pathlib import Path
import pytest

# Load the hyphenated executable under a conventional private module alias.
WATCHDOG_SCRIPT = Path(__file__).resolve().parents[1] / "sglang-watchdog.py"
WATCHDOG_SPEC = importlib.util.spec_from_file_location("sglang_watchdog", WATCHDOG_SCRIPT)
assert WATCHDOG_SPEC is not None and WATCHDOG_SPEC.loader is not None
WATCHDOG_MODULE = importlib.util.module_from_spec(WATCHDOG_SPEC)
sys.modules[WATCHDOG_SPEC.name] = WATCHDOG_MODULE
WATCHDOG_SPEC.loader.exec_module(WATCHDOG_MODULE)

# All imports from the loaded module under test.
from sglang_watchdog import (
    read_pid_cmdline,
    read_pid_user,
    read_pid_cgroup,
    read_pid_environ,
    read_pid_parent_chain,
    read_pid_start_time,
    ProcSnapshot,
    KillEntry,
    KillEvent,
)
from sglang_watchdog import KillCache, classify
from sglang_watchdog import is_kill_process
from sglang_watchdog import EventWriter

SELF = os.getpid()


class TestProcHelpers:
    def test_read_pid_cmdline_returns_list_of_strings(self):
        result = read_pid_cmdline(SELF)
        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(s, str) for s in result)

    def test_read_pid_cmdline_missing_pid_returns_empty(self):
        assert read_pid_cmdline(999999999) == []

    def test_read_pid_user_returns_string(self):
        result = read_pid_user(SELF)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_read_pid_user_missing_pid_returns_unknown(self):
        assert read_pid_user(999999999) == "unknown"

    def test_read_pid_cgroup_returns_string(self):
        result = read_pid_cgroup(SELF)
        assert isinstance(result, str)
        assert result == "bare-metal" or len(result) == 12

    def test_read_pid_environ_returns_dict(self):
        result = read_pid_environ(SELF)
        assert isinstance(result, dict)
        assert "PATH" in result

    def test_read_pid_environ_missing_pid_returns_empty(self):
        assert read_pid_environ(999999999) == {}

    def test_read_pid_parent_chain_returns_list(self):
        result = read_pid_parent_chain(SELF)
        assert isinstance(result, list)
        assert len(result) >= 1
        assert "pid" in result[0]
        assert "comm" in result[0]
        assert "cmdline" in result[0]

    def test_read_pid_start_time_returns_int(self):
        result = read_pid_start_time(SELF)
        assert isinstance(result, int)
        assert result > 0

    def test_read_pid_start_time_missing_pid_returns_zero(self):
        assert read_pid_start_time(999999999) == 0

    def test_read_pid_cgroup_missing_pid_returns_bare_metal(self):
        assert read_pid_cgroup(999999999) == "bare-metal"

    def test_read_pid_parent_chain_missing_pid_returns_empty(self):
        assert read_pid_parent_chain(999999999) == []


class TestKillCache:
    def _make_entry(self, seen_at, cmdline=None, pid=9999):
        return KillEntry(
            pid=pid,
            user="minchsun",
            cmdline=cmdline or ["xargs", "-r", "kill", "-9", "48291"],
            env={},
            container_id="bare-metal",
            parent_chain=[],
            seen_at=seen_at,
        )

    def test_query_returns_none_when_empty(self):
        cache = KillCache()
        assert cache.query(around_time=time.time(), victim_pid=48291) is None

    def test_query_returns_entry_within_window(self):
        cache = KillCache()
        now = time.time()
        entry = self._make_entry(seen_at=now)
        cache.add(entry)
        result = cache.query(around_time=now, victim_pid=48291)
        assert result is not None
        assert result.user == "minchsun"

    def test_query_prefers_high_confidence_match(self):
        cache = KillCache()
        now = time.time()
        # medium match: victim PID not in cmdline
        cache.add(self._make_entry(seen_at=now, cmdline=["kill", "-9", "11111"], pid=100))
        # high match: victim PID in cmdline
        cache.add(self._make_entry(seen_at=now, cmdline=["xargs", "kill", "-9", "48291"], pid=200))
        result = cache.query(around_time=now, victim_pid=48291)
        assert result.pid == 200

    def test_query_returns_none_for_expired_entries(self):
        cache = KillCache(window_secs=0.1)
        entry = self._make_entry(seen_at=time.time() - 1.0)
        cache.add(entry)
        result = cache.query(around_time=time.time(), victim_pid=48291)
        assert result is None

    def test_add_is_thread_safe(self):
        cache = KillCache()
        errors = []

        def add_entries():
            for i in range(50):
                try:
                    cache.add(self._make_entry(seen_at=time.time(), pid=i))
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=add_entries) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []


def _make_victim(user="jialzhu", container_id="abc123def456", pid=48291):
    return ProcSnapshot(
        pid=pid,
        user=user,
        cmdline=["python3", "-m", "sglang.launch_server"],
        start_time=12345,
        container_id=container_id,
        parent_chain=[],
        snapshot_time=time.time(),
    )


def _make_suspect(user="minchsun", container_id="bare-metal", cmdline=None, pid=48305):
    return KillEntry(
        pid=pid,
        user=user,
        cmdline=cmdline or ["xargs", "-r", "kill", "-9", "48291"],
        env={"HOME": f"/home/{user}"},
        container_id=container_id,
        parent_chain=[],
        seen_at=time.time(),
    )


class TestClassify:
    def test_cross_kill_different_users(self):
        cls, conf = classify(_make_victim(user="jialzhu"), _make_suspect(user="minchsun"))
        assert cls == "CROSS-KILL"
        assert conf == "high"

    def test_cross_kill_victim_in_container_suspect_bare_metal(self):
        victim = _make_victim(user="jialzhu", container_id="abc123def456")
        suspect = _make_suspect(user="jialzhu", container_id="bare-metal")
        cls, conf = classify(victim, suspect)
        assert cls == "CROSS-KILL"

    def test_self_kill_same_user_same_container(self):
        victim = _make_victim(user="jialzhu", container_id="abc123def456")
        suspect = _make_suspect(user="jialzhu", container_id="abc123def456")
        cls, conf = classify(victim, suspect)
        assert cls == "SELF-KILL"

    def test_unmatched_when_no_suspect(self):
        cls, conf = classify(_make_victim(), None)
        assert cls == "UNMATCHED"
        assert conf == "n/a"

    def test_confidence_high_when_victim_pid_in_cmdline(self):
        suspect = _make_suspect(cmdline=["xargs", "kill", "-9", "48291"])
        _, conf = classify(_make_victim(pid=48291), suspect)
        assert conf == "high"

    def test_confidence_medium_when_victim_pid_not_in_cmdline(self):
        suspect = _make_suspect(cmdline=["kill", "-9", "99999"])
        _, conf = classify(_make_victim(pid=48291), suspect)
        assert conf == "medium"


class TestKillPatterns:
    def test_kill_command_is_suspect(self):
        assert is_kill_process("kill", ["kill", "-9", "12345"]) is True

    def test_pkill_is_suspect(self):
        assert is_kill_process("pkill", ["pkill", "sglang"]) is True

    def test_killall_is_suspect(self):
        assert is_kill_process("killall", ["killall", "python3"]) is True

    def test_xargs_with_kill_is_suspect(self):
        assert is_kill_process("xargs", ["xargs", "-r", "kill", "-9"]) is True

    def test_xargs_without_kill_is_not_suspect(self):
        assert is_kill_process("xargs", ["xargs", "echo", "hello"]) is False

    def test_python3_is_not_suspect(self):
        assert is_kill_process("python3", ["python3", "-m", "sglang.launch_server"]) is False

    def test_bash_is_not_suspect(self):
        assert is_kill_process("bash", ["bash", "stop.sh"]) is False


class TestEventWriter:
    def _make_event(self, classification="CROSS-KILL", confidence="high", with_suspect=True):
        victim = _make_victim(user="jialzhu", container_id="abc123def456", pid=48291)
        suspect = _make_suspect(
            user="minchsun",
            container_id="bare-metal",
            cmdline=["xargs", "-r", "kill", "-9", "48291"],
        ) if with_suspect else None
        return KillEvent(
            victim=victim,
            event_time=1747483921.432,
            suspect=suspect,
            classification=classification,
            confidence=confidence,
        )

    def test_human_log_contains_classification(self, tmp_path):
        log = tmp_path / "test.log"
        jsonl = tmp_path / "test.jsonl"
        writer = EventWriter(str(log), str(jsonl))
        writer.write(self._make_event())
        content = log.read_text()
        assert "CROSS-KILL" in content
        assert "jialzhu" in content
        assert "minchsun" in content

    def test_jsonl_is_valid_json(self, tmp_path):
        log = tmp_path / "test.log"
        jsonl = tmp_path / "test.jsonl"
        writer = EventWriter(str(log), str(jsonl))
        writer.write(self._make_event())
        line = jsonl.read_text().strip()
        obj = json_mod.loads(line)
        assert obj["classification"] == "CROSS-KILL"
        assert obj["victim"]["user"] == "jialzhu"
        assert obj["suspect"]["user"] == "minchsun"

    def test_jsonl_unmatched_has_no_suspect(self, tmp_path):
        log = tmp_path / "test.log"
        jsonl = tmp_path / "test.jsonl"
        writer = EventWriter(str(log), str(jsonl))
        writer.write(self._make_event(classification="UNMATCHED", confidence="n/a", with_suspect=False))
        obj = json_mod.loads(jsonl.read_text().strip())
        assert obj["classification"] == "UNMATCHED"
        assert obj["suspect"] is None

    def test_multiple_events_append_to_log(self, tmp_path):
        log = tmp_path / "test.log"
        jsonl = tmp_path / "test.jsonl"
        writer = EventWriter(str(log), str(jsonl))
        writer.write(self._make_event())
        writer.write(self._make_event(classification="SELF-KILL"))
        lines = [l for l in jsonl.read_text().strip().splitlines() if l]
        assert len(lines) == 2


class TestSmoke:
    def test_daemon_starts_and_runs_without_crash(self, tmp_path):
        """Start the daemon for 2 seconds, verify no crash and log files created."""
        log = tmp_path / "smoke.log"
        jsonl = tmp_path / "smoke.jsonl"

        proc = subprocess.Popen(
            [
                sys.executable,
                str(WATCHDOG_SCRIPT),
                "--log", str(log),
                "--jsonl", str(jsonl),
                "--skip-docker-check",   # allow running inside Docker for tests
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        time.sleep(2)
        proc.terminate()
        proc.wait(timeout=5)

        # Must not have crashed (exit code from terminate = -15, acceptable)
        assert proc.returncode in (-15, 0, 1), f"Unexpected exit: {proc.returncode}"

        # Log files must exist (created on startup)
        assert log.exists(), "human log file was not created"
        assert jsonl.exists(), "jsonl log file was not created"

    def test_daemon_exits_on_docker_without_flag(self, tmp_path):
        """Daemon must exit non-zero if run inside Docker without --skip-docker-check."""
        log = tmp_path / "smoke.log"
        jsonl = tmp_path / "smoke.jsonl"

        # Only meaningful when running inside Docker (/.dockerenv present)
        if not Path("/.dockerenv").exists():
            pytest.skip("not running inside Docker")

        proc = subprocess.run(
            [
                sys.executable,
                str(WATCHDOG_SCRIPT),
                "--log", str(log),
                "--jsonl", str(jsonl),
            ],
            capture_output=True,
            timeout=5,
        )
        assert proc.returncode != 0
        assert b"Docker" in proc.stderr or b"docker" in proc.stderr
