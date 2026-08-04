#!/usr/bin/env python3
"""Non-GPU unit tests for portable artifact and validation helpers."""

from __future__ import annotations

import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


class ArtifactTests(unittest.TestCase):
    def run_tool(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "_artifacts.py"), *args],
            check=True,
            text=True,
            capture_output=True,
        )

    def test_reference_only_snapshot_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.pkl"
            source.write_bytes(b"trusted-test-snapshot")
            created = self.run_tool(
                "create",
                "--artifacts-dir",
                str(root / "artifacts"),
                "--run-id",
                "test-run",
                "--tool",
                "unit-test",
                "--tool-arg",
                "attempts=1",
                "--",
                "--model-path",
                "/models/example",
            )
            run_dir = Path(created.stdout.strip())
            self.run_tool(
                "reference",
                "--run-dir",
                str(run_dir),
                "--path",
                str(source),
                "--label",
                "crash_snapshot",
            )
            self.run_tool(
                "finish",
                "--run-dir",
                str(run_dir),
                "--status",
                "passed",
                "--exit-code",
                "0",
            )
            self.run_tool("refresh", "--run-dir", str(run_dir))
            self.run_tool("manifest", "--run-dir", str(run_dir))

            source_record = json.loads(
                (run_dir / "crash_snapshot" / "source.json").read_text()
            )
            self.assertEqual(source_record["mode"], "referenced")
            self.assertFalse((run_dir / "crash_snapshot" / "snapshot.pkl").exists())
            config = json.loads((run_dir / "config.json").read_text())
            self.assertIn("python", config["software_versions"])
            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertTrue(any(item["path"] == "summary.json" for item in manifest["files"]))

    def test_existing_run_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            command = [
                sys.executable,
                str(SCRIPTS / "_artifacts.py"),
                "create",
                "--artifacts-dir",
                temporary,
                "--run-id",
                "same-run",
                "--tool",
                "unit-test",
            ]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)

    def test_manifest_can_skip_oversized_content_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            created = self.run_tool(
                "create",
                "--artifacts-dir",
                str(root / "artifacts"),
                "--run-id",
                "limited-hash",
                "--tool",
                "unit-test",
            )
            run_dir = Path(created.stdout.strip())
            large = run_dir / "core_dump" / "gpu" / "gpucore.1.gpu"
            large.write_bytes(b"larger-than-limit")
            self.run_tool(
                "manifest",
                "--run-dir",
                str(run_dir),
                "--max-hash-bytes",
                "1",
            )
            manifest = json.loads((run_dir / "manifest.json").read_text())
            record = next(
                item
                for item in manifest["files"]
                if item["path"] == "core_dump/gpu/gpucore.1.gpu"
            )
            self.assertIsNone(record["sha256"])
            self.assertEqual(record["hash_status"], "skipped_size_limit")


class PressureValidationTests(unittest.TestCase):
    def test_native_benchmark_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmark.jsonl"
            results.write_text(
                json.dumps(
                    {
                        "request_rate": 4,
                        "max_concurrency": 64,
                        "duration": 2.5,
                        "completed": 10,
                        "request_throughput": 4.0,
                        "output_throughput": 100.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "summary.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate_pressure_results.py"),
                    "--results",
                    str(results),
                    "--expected-requests",
                    "10",
                    "--output",
                    str(output),
                    "--strict",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(output.read_text())
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["completed_requests"], 10)

    def test_missing_requests_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "benchmark.jsonl"
            results.write_text('{"completed": 9}\n', encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate_pressure_results.py"),
                    "--results",
                    str(results),
                    "--expected-requests",
                    "10",
                    "--output",
                    str(root / "summary.json"),
                ],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 4)


class RequestCaptureTests(unittest.TestCase):
    def test_runtime_configuration_posts_expected_payload(self) -> None:
        received: dict[str, object] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                length = int(self.headers.get("Content-Length", "0"))
                received["path"] = self.path
                received["payload"] = json.loads(self.rfile.read(length))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"success": true}')

            def log_message(self, _format: str, *args: object) -> None:
                del args

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                receipt = Path(temporary) / "receipt.json"
                endpoint = f"http://127.0.0.1:{server.server_port}"
                result = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "configure_request_capture.py"),
                        "--endpoint",
                        endpoint,
                        "--crash-dump-dir",
                        "/server/crash",
                        "--completed-dump-dir",
                        "/server/completed",
                        "--completed-dump-threshold",
                        "3",
                        "--receipt",
                        str(receipt),
                    ],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(received["path"], "/configure_logging")
                self.assertEqual(
                    received["payload"],
                    {
                        "crash_dump_folder": "/server/crash",
                        "dump_requests_folder": "/server/completed",
                        "dump_requests_threshold": 3,
                    },
                )
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                self.assertEqual(saved["response_status"], 200)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()


class PublicCommandSmokeTests(unittest.TestCase):
    def run_checked(
        self, command: list[str], *, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(command, text=True, capture_output=True, env=env)
        self.assertEqual(
            result.returncode,
            0,
            f"command failed: {command!r}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        return result

    def test_all_public_commands_support_help(self) -> None:
        commands = [
            [str(SCRIPTS / "safety_preflight.sh")],
            [str(SCRIPTS / "launch_debug_server.sh")],
            [str(SCRIPTS / "run_request_repro.sh")],
            [str(SCRIPTS / "run_pressure_test.sh")],
            [sys.executable, str(SCRIPTS / "configure_request_capture.py")],
            [sys.executable, str(SCRIPTS / "inspect_crash_dump.py")],
            [sys.executable, str(SCRIPTS / "replay_crash_snapshot.py")],
            [str(SCRIPTS / "aiter" / "run_request_capture.sh")],
            [str(SCRIPTS / "aiter" / "run_allreduce_repro.sh")],
            [str(SCRIPTS / "aiter" / "build_aiter_with_patch.sh")],
            [str(SCRIPTS / "core" / "launch_rocm_core_capture.sh")],
            [str(SCRIPTS / "core" / "recover_host_core_pattern.sh")],
            [str(SCRIPTS / "offline" / "analyze_rocm_coredump.sh")],
        ]
        for command in commands:
            with self.subTest(command=command):
                self.run_checked([*command, "--help"])

    def test_all_public_dry_runs_are_side_effect_free(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifacts = root / "artifacts"
            receipt = root / "receipt.json"
            request_dump = root / "request-dump"
            build_output = root / "build-output"
            analysis_output = root / "analysis-output"

            snapshot = root / "snapshot.pkl"
            with snapshot.open("wb") as stream:
                pickle.dump(
                    {
                        "requests": [
                            (
                                {},
                                {
                                    "output_ids": [],
                                    "meta_info": {"finish_reason": "stop"},
                                },
                                0.0,
                                0.1,
                            )
                        ]
                    },
                    stream,
                )

            source = root / "aiter-source"
            (source / "csrc" / "include").mkdir(parents=True)
            (source / "csrc" / "include" / "custom_all_reduce.cuh").touch()
            (source / "aiter" / "jit").mkdir(parents=True)
            (source / "aiter" / "jit" / "module_aiter_core.so").touch()

            core_dir = root / "cores"
            core_dir.mkdir()
            (core_dir / "gpucore.123.gpu").touch()
            host_core_dir = root / "host-cores"
            host_core_dir.mkdir()
            (host_core_dir / "core.123").touch()
            executable = root / "python"
            executable.touch()

            recovery_run = root / "recovery-run"
            recovery_state = recovery_run / "core_dump" / "host"
            recovery_state.mkdir(parents=True)
            pattern_file = root / "core_pattern"
            original_pattern = "|/usr/lib/systemd/systemd-coredump %P"
            active_pattern = str(recovery_state / "core.%p")
            pattern_file.write_text(active_pattern + "\n", encoding="utf-8")
            (recovery_state / "core_pattern.before").write_text(
                original_pattern + "\n", encoding="utf-8"
            )
            (recovery_state / "core_pattern.active").write_text(
                active_pattern + "\n", encoding="utf-8"
            )
            (recovery_state / "core_pattern.path").write_text(
                str(pattern_file) + "\n", encoding="utf-8"
            )

            env = os.environ.copy()
            env.update({"HSA_COREDUMP": "0", "HOST_COREDUMP": "0"})
            commands = [
                [
                    str(SCRIPTS / "safety_preflight.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--dry-run",
                ],
                [
                    str(SCRIPTS / "launch_debug_server.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--entrypoint",
                    "module",
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "run_request_repro.sh"),
                    "--snapshot",
                    str(snapshot),
                    "--attempts",
                    "1",
                    "--endpoint",
                    "http://127.0.0.1:30000",
                    "--artifacts-dir",
                    str(artifacts),
                    "--entrypoint",
                    "module",
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "run_pressure_test.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--rounds",
                    "2",
                    "--entrypoint",
                    "module",
                    "--dry-run",
                    "--",
                    "--backend",
                    "sglang",
                    "--num-prompts",
                    "1",
                ],
                [
                    sys.executable,
                    str(SCRIPTS / "configure_request_capture.py"),
                    "--endpoint",
                    "http://127.0.0.1:1",
                    "--crash-dump-dir",
                    str(request_dump),
                    "--receipt",
                    str(receipt),
                    "--dry-run",
                ],
                [
                    sys.executable,
                    str(SCRIPTS / "replay_crash_snapshot.py"),
                    "--snapshot",
                    str(snapshot),
                    "--endpoint",
                    "http://127.0.0.1:1",
                    "--dry-run",
                ],
                [
                    str(SCRIPTS / "aiter" / "run_request_capture.sh"),
                    "--snapshot",
                    str(snapshot),
                    "--attempts",
                    "1",
                    "--request-index",
                    "0",
                    "--endpoint",
                    "http://127.0.0.1:30000",
                    "--world-size",
                    "8",
                    "--target-call",
                    "2",
                    "--failure-trigger",
                    "model.layers.1.norm:input0",
                    "--tensor-width",
                    "4096",
                    "--artifacts-dir",
                    str(artifacts),
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "aiter" / "run_allreduce_repro.sh"),
                    "--world-size",
                    "8",
                    "--artifacts-dir",
                    str(artifacts),
                    "--dry-run",
                ],
                [
                    str(SCRIPTS / "aiter" / "build_aiter_with_patch.sh"),
                    "--source-dir",
                    str(source),
                    "--output-dir",
                    str(build_output),
                    "--dry-run",
                ],
                [
                    str(SCRIPTS / "offline" / "analyze_rocm_coredump.sh"),
                    "--core-dir",
                    str(core_dir),
                    "--host-core-dir",
                    str(host_core_dir),
                    "--executable",
                    str(executable),
                    "--output-dir",
                    str(analysis_output),
                    "--dry-run",
                ],
            ]
            for command in commands:
                with self.subTest(command=command):
                    self.run_checked(command, env=env)

            core_env = env.copy()
            core_env.update(
                {
                    "HSA_COREDUMP": "1",
                    "HOST_COREDUMP": "1",
                    "SGLANG_DEBUG_CORE_PATTERN_FILE": str(pattern_file),
                    "SGLANG_DEBUG_CORE_PATTERN_LOCK": str(root / "core.lock"),
                }
            )
            core_env.pop("HSA_COREDUMP_FILE", None)
            self.run_checked(
                [
                    str(SCRIPTS / "core" / "launch_rocm_core_capture.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "core-dry-run",
                    "--entrypoint",
                    "module",
                    "--min-free-gb",
                    "1",
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                env=core_env,
            )
            self.run_checked(
                [
                    str(SCRIPTS / "core" / "recover_host_core_pattern.sh"),
                    "--run-dir",
                    str(recovery_run),
                    "--dry-run",
                ],
                env=core_env,
            )

            self.assertFalse(artifacts.exists())
            self.assertFalse(receipt.exists())
            self.assertFalse(request_dump.exists())
            self.assertFalse(build_output.exists())
            self.assertFalse(analysis_output.exists())
            self.assertEqual(pattern_file.read_text().strip(), active_pattern)

    def test_pressure_rounds_aggregate_native_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            fake_bin.mkdir()

            fake_sglang = fake_bin / "sglang"
            fake_sglang.write_text(
                """#!/usr/bin/env python3
import json
import sys
from pathlib import Path

args = sys.argv[1:]
index = args.index("--output-file")
output = Path(args[index + 1])
output.write_text(json.dumps({"completed": 1}) + "\\n", encoding="utf-8")
""",
                encoding="utf-8",
            )
            fake_sglang.chmod(0o755)

            fake_ps = fake_bin / "ps"
            fake_ps.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            fake_ps.chmod(0o755)

            fake_df = fake_bin / "df"
            fake_df.write_text(
                """#!/usr/bin/env python3
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print("fake 99999999 0 99999999 0% /")
""",
                encoding="utf-8",
            )
            fake_df.chmod(0o755)

            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + env["PATH"],
                    "HSA_COREDUMP": "0",
                    "HOST_COREDUMP": "0",
                    "SGLANG_DEBUG_STOP_ON_FAILURE": "0",
                }
            )
            artifacts = root / "artifacts"
            self.run_checked(
                [
                    str(SCRIPTS / "run_pressure_test.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "pressure-rounds",
                    "--rounds",
                    "2",
                    "--entrypoint",
                    "cli",
                    "--",
                    "--num-prompts",
                    "1",
                ],
                env=env,
            )

            run_dir = artifacts / "pressure-rounds"
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["requested_rounds"], 2)
            self.assertEqual(summary["attempted_rounds"], 2)
            self.assertEqual(summary["passed_rounds"], 2)
            self.assertTrue(
                (run_dir / "client" / "round-0002" / "summary.json").is_file()
            )

    def test_generic_workflows_reject_host_core_intent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / "snapshot.pkl"
            snapshot.write_bytes(b"host-core-intent-is-rejected-before-loading")
            artifacts = root / "artifacts"
            env = os.environ.copy()
            env.update({"HSA_COREDUMP": "0", "HOST_COREDUMP": "1"})

            commands = [
                [
                    str(SCRIPTS / "launch_debug_server.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--entrypoint",
                    "cli",
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "run_request_repro.sh"),
                    "--snapshot",
                    str(snapshot),
                    "--attempts",
                    "1",
                    "--endpoint",
                    "http://127.0.0.1:30000",
                    "--artifacts-dir",
                    str(artifacts),
                    "--entrypoint",
                    "cli",
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "run_pressure_test.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--entrypoint",
                    "cli",
                    "--dry-run",
                    "--",
                    "--num-prompts",
                    "1",
                ],
                [
                    str(SCRIPTS / "aiter" / "run_request_capture.sh"),
                    "--snapshot",
                    str(snapshot),
                    "--attempts",
                    "1",
                    "--request-index",
                    "0",
                    "--endpoint",
                    "http://127.0.0.1:30000",
                    "--world-size",
                    "1",
                    "--target-call",
                    "0",
                    "--failure-trigger",
                    "model.norm:input0",
                    "--tensor-width",
                    "1",
                    "--artifacts-dir",
                    str(artifacts),
                    "--dry-run",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                [
                    str(SCRIPTS / "aiter" / "run_allreduce_repro.sh"),
                    "--world-size",
                    "1",
                    "--artifacts-dir",
                    str(artifacts),
                    "--dry-run",
                ],
            ]
            for command in commands:
                with self.subTest(command=command):
                    result = subprocess.run(
                        command, text=True, capture_output=True, env=env
                    )
                    self.assertEqual(result.returncode, 3, result.stderr)
                    self.assertIn("dedicated core", result.stderr.lower())

            self.assertFalse(artifacts.exists())

    def test_pressure_rounds_can_stop_after_first_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            counter = root / "invocations.txt"

            fake_sglang = fake_bin / "sglang"
            fake_sglang.write_text(
                """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
output = Path(args[args.index("--output-file") + 1])
output.write_text(json.dumps({"completed": 0}) + "\\n", encoding="utf-8")
counter = Path(os.environ["FAKE_INVOCATION_COUNTER"])
counter.write_text(counter.read_text() + "1\\n" if counter.exists() else "1\\n")
""",
                encoding="utf-8",
            )
            fake_sglang.chmod(0o755)

            fake_ps = fake_bin / "ps"
            fake_ps.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            fake_ps.chmod(0o755)

            fake_df = fake_bin / "df"
            fake_df.write_text(
                """#!/usr/bin/env python3
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print("fake 99999999 0 99999999 0% /")
""",
                encoding="utf-8",
            )
            fake_df.chmod(0o755)

            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + env["PATH"],
                    "FAKE_INVOCATION_COUNTER": str(counter),
                    "HSA_COREDUMP": "0",
                    "HOST_COREDUMP": "0",
                    "SGLANG_DEBUG_STOP_ON_FAILURE": "1",
                }
            )
            artifacts = root / "artifacts"
            result = subprocess.run(
                [
                    str(SCRIPTS / "run_pressure_test.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "stop-on-failure",
                    "--rounds",
                    "3",
                    "--entrypoint",
                    "cli",
                    "--",
                    "--num-prompts",
                    "1",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(result.returncode, 4, result.stderr)
            self.assertEqual(counter.read_text().splitlines(), ["1"])
            summary = json.loads(
                (artifacts / "stop-on-failure" / "summary.json").read_text()
            )
            self.assertEqual(summary["attempted_rounds"], 1)
            self.assertEqual(summary["failed_rounds"], 1)
            self.assertTrue(summary["stopped_early"])


class CoreCaptureTests(unittest.TestCase):
    def test_paired_capture_restores_pattern_and_records_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            fake_bin.mkdir()

            fake_sglang = fake_bin / "sglang"
            fake_sglang.write_text(
                """#!/usr/bin/env python3
import os
from pathlib import Path

pid = str(os.getpid())
gpu_core = Path(os.environ["HSA_COREDUMP_FILE"].replace("%p", pid))
gpu_core.write_bytes(b"fake-gpu-core")
pattern_file = Path(os.environ["FAKE_CORE_PATTERN_FILE"])
host_pattern = pattern_file.read_text(encoding="utf-8").strip()
Path(host_pattern.replace("%p", pid)).write_bytes(b"fake-host-core")
raise SystemExit(17)
""",
                encoding="utf-8",
            )
            fake_sglang.chmod(0o755)

            fake_ps = fake_bin / "ps"
            fake_ps.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            fake_ps.chmod(0o755)

            fake_df = fake_bin / "df"
            fake_df.write_text(
                """#!/usr/bin/env python3
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print("fake 999999999 0 999999999 0% /")
""",
                encoding="utf-8",
            )
            fake_df.chmod(0o755)

            original_pattern = "|/usr/lib/systemd/systemd-coredump %P %u %g"
            pattern_file = root / "core_pattern"
            pattern_file.write_text(original_pattern + "\n", encoding="utf-8")
            artifacts = root / "artifacts"
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + env["PATH"],
                    "HSA_COREDUMP": "1",
                    "HOST_COREDUMP": "1",
                    "SGLANG_DEBUG_CORE_PATTERN_FILE": str(pattern_file),
                    "SGLANG_DEBUG_CORE_PATTERN_LOCK": str(root / "core.lock"),
                    "FAKE_CORE_PATTERN_FILE": str(pattern_file),
                }
            )
            env.pop("HSA_COREDUMP_FILE", None)
            result = subprocess.run(
                [
                    str(SCRIPTS / "core" / "launch_rocm_core_capture.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "paired-core",
                    "--entrypoint",
                    "cli",
                    "--min-free-gb",
                    "1",
                    "--settle-timeout",
                    "5",
                    "--stable-seconds",
                    "1",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertEqual(pattern_file.read_text().strip(), original_pattern)

            run_dir = artifacts / "paired-core"
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["server_exit_code"], 17)
            self.assertEqual(summary["gpu_core_count"], 1)
            self.assertEqual(summary["host_core_count"], 1)
            self.assertEqual(summary["paired_core_count"], 1)
            self.assertEqual(len(summary["paired_pids"]), 1)
            self.assertEqual(summary["core_pattern_restore_exit"], 0)
            self.assertEqual(summary["manifest_hash_mode"], "size-limited")
            host_dir = run_dir / "core_dump" / "host"
            self.assertEqual(
                (host_dir / "core_pattern.before").read_text().strip(),
                original_pattern,
            )
            self.assertEqual(
                (host_dir / "core_pattern.after").read_text().strip(),
                original_pattern,
            )
            self.assertEqual(
                (host_dir / "core_pattern.restore_status").read_text().strip(),
                "restored",
            )

    def test_empty_requested_core_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            fake_bin.mkdir()

            fake_sglang = fake_bin / "sglang"
            fake_sglang.write_text(
                """#!/usr/bin/env python3
import os
from pathlib import Path

Path(os.environ["HSA_COREDUMP_FILE"].replace("%p", str(os.getpid()))).touch()
raise SystemExit(17)
""",
                encoding="utf-8",
            )
            fake_sglang.chmod(0o755)

            fake_ps = fake_bin / "ps"
            fake_ps.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            fake_ps.chmod(0o755)

            fake_df = fake_bin / "df"
            fake_df.write_text(
                """#!/usr/bin/env python3
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print("fake 999999999 0 999999999 0% /")
""",
                encoding="utf-8",
            )
            fake_df.chmod(0o755)

            artifacts = root / "artifacts"
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + env["PATH"],
                    "HSA_COREDUMP": "1",
                    "HOST_COREDUMP": "0",
                }
            )
            env.pop("HSA_COREDUMP_FILE", None)
            result = subprocess.run(
                [
                    str(SCRIPTS / "core" / "launch_rocm_core_capture.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "empty-core",
                    "--entrypoint",
                    "cli",
                    "--min-free-gb",
                    "1",
                    "--settle-timeout",
                    "5",
                    "--stable-seconds",
                    "1",
                    "--max-hash-gb",
                    "0",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(result.returncode, 5, result.stderr)
            summary = json.loads(
                (artifacts / "empty-core" / "summary.json").read_text()
            )
            self.assertEqual(summary["status"], "inconclusive")
            self.assertEqual(summary["gpu_core_count"], 0)
            self.assertEqual(summary["empty_gpu_core_count"], 1)
            self.assertFalse(summary["capture_satisfied"])
            self.assertEqual(summary["manifest_hash_mode"], "full")
            manifest = json.loads(
                (artifacts / "empty-core" / "manifest.json").read_text()
            )
            core_record = next(
                item
                for item in manifest["files"]
                if item["path"].startswith("core_dump/gpu/gpucore.")
            )
            self.assertEqual(core_record["hash_status"], "computed")

    def test_term_signal_restores_host_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fake_bin = root / "bin"
            fake_bin.mkdir()

            fake_sglang = fake_bin / "sglang"
            fake_sglang.write_text(
                """#!/usr/bin/env python3
import time

time.sleep(60)
""",
                encoding="utf-8",
            )
            fake_sglang.chmod(0o755)

            fake_ps = fake_bin / "ps"
            fake_ps.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            fake_ps.chmod(0o755)

            fake_df = fake_bin / "df"
            fake_df.write_text(
                """#!/usr/bin/env python3
print("Filesystem 1024-blocks Used Available Capacity Mounted on")
print("fake 999999999 0 999999999 0% /")
""",
                encoding="utf-8",
            )
            fake_df.chmod(0o755)

            original_pattern = "|/usr/lib/systemd/systemd-coredump %P %u %g"
            pattern_file = root / "core_pattern"
            pattern_file.write_text(original_pattern + "\n", encoding="utf-8")
            artifacts = root / "artifacts"
            env = os.environ.copy()
            env.update(
                {
                    "PATH": str(fake_bin) + os.pathsep + env["PATH"],
                    "HSA_COREDUMP": "0",
                    "HOST_COREDUMP": "1",
                    "SGLANG_DEBUG_CORE_PATTERN_FILE": str(pattern_file),
                    "SGLANG_DEBUG_CORE_PATTERN_LOCK": str(root / "core.lock"),
                }
            )
            env.pop("HSA_COREDUMP_FILE", None)
            process = subprocess.Popen(
                [
                    str(SCRIPTS / "core" / "launch_rocm_core_capture.sh"),
                    "--artifacts-dir",
                    str(artifacts),
                    "--run-id",
                    "interrupted-core",
                    "--entrypoint",
                    "cli",
                    "--min-free-gb",
                    "1",
                    "--settle-timeout",
                    "5",
                    "--stable-seconds",
                    "1",
                    "--",
                    "--model-path",
                    "/models/example",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            run_dir = artifacts / "interrupted-core"
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                server_pid_path = run_dir / "server" / "server.pid"
                group_ready = False
                if server_pid_path.is_file():
                    server_pid = int(server_pid_path.read_text().strip())
                    try:
                        group_ready = os.getpgid(server_pid) == server_pid
                    except ProcessLookupError:
                        group_ready = False
                if group_ready and pattern_file.read_text().strip() != original_pattern:
                    break
                if process.poll() is not None:
                    break
                time.sleep(0.05)
            self.assertIsNone(process.poll(), "capture wrapper exited before signal")
            self.assertNotEqual(pattern_file.read_text().strip(), original_pattern)

            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=15)
            self.assertEqual(
                process.returncode,
                143,
                f"stdout:\n{stdout}\nstderr:\n{stderr}",
            )
            self.assertEqual(pattern_file.read_text().strip(), original_pattern)
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["status"], "interrupted")
            self.assertEqual(summary["signal"], "TERM")
            self.assertEqual(summary["core_pattern_restore_exit"], 0)

    def test_recovery_restores_only_an_exact_active_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pattern_file = root / "core_pattern"
            original = "|original-handler %P"
            pattern_file.write_text(original + "\n", encoding="utf-8")
            env = os.environ.copy()
            env.update(
                {
                    "SGLANG_DEBUG_CORE_PATTERN_FILE": str(pattern_file),
                    "SGLANG_DEBUG_CORE_PATTERN_LOCK": str(root / "core.lock"),
                }
            )

            run_dir = root / "run"
            state_dir = run_dir / "core_dump" / "host"
            state_dir.mkdir(parents=True)
            active = str(state_dir / "core.%p")
            install = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "core" / "_core_pattern.py"),
                    "install",
                    "--pattern-file",
                    str(pattern_file),
                    "--state-dir",
                    str(state_dir),
                    "--active",
                    active,
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(install.returncode, 0, install.stderr)
            self.assertEqual(pattern_file.read_text().strip(), active)

            check = subprocess.run(
                [
                    str(SCRIPTS / "core" / "recover_host_core_pattern.sh"),
                    "--run-dir",
                    str(run_dir),
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(check.returncode, 5)

            apply = subprocess.run(
                [
                    str(SCRIPTS / "core" / "recover_host_core_pattern.sh"),
                    "--run-dir",
                    str(run_dir),
                    "--apply",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(apply.returncode, 0, apply.stderr)
            self.assertEqual(pattern_file.read_text().strip(), original)

            conflict_run = root / "conflict-run"
            conflict_state = conflict_run / "core_dump" / "host"
            conflict_state.mkdir(parents=True)
            conflict_active = str(conflict_state / "core.%p")
            pattern_file.write_text(original + "\n", encoding="utf-8")
            install = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "core" / "_core_pattern.py"),
                    "install",
                    "--pattern-file",
                    str(pattern_file),
                    "--state-dir",
                    str(conflict_state),
                    "--active",
                    conflict_active,
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(install.returncode, 0, install.stderr)
            conflicting_value = "|newer-independent-handler %P"
            pattern_file.write_text(conflicting_value + "\n", encoding="utf-8")
            refused = subprocess.run(
                [
                    str(SCRIPTS / "core" / "recover_host_core_pattern.sh"),
                    "--run-dir",
                    str(conflict_run),
                    "--apply",
                ],
                text=True,
                capture_output=True,
                env=env,
            )
            self.assertEqual(refused.returncode, 6)
            self.assertEqual(pattern_file.read_text().strip(), conflicting_value)


if __name__ == "__main__":
    unittest.main()
