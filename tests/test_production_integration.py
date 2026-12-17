"""Real CLI/worker/subprocess/SQLite integration; no real disk, SMART or network."""

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPO = "fixture/model"
REV = "a" * 40
PAYLOADS = {"config.json": b'{"fixture":true}\n', "weights.bin": b"synthetic weights"}
UUID = "12345678-1234-1234-1234-123456789abc"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux process supervision only")
class ProductionIntegrationTests(unittest.TestCase):
    def setUp(self):
        # Do not use inherited TMPDIR, which could point to the real archive.
        tmp = tempfile.TemporaryDirectory(prefix="archive-integration-", dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.archive = self.root / "archive"
        self.archive.mkdir()
        self.repo_path = self.archive / "models" / REPO / REV
        self.database = self.root / "state/production.sqlite3"
        (self.root / ".integration-fixture").touch()
        shutil.copytree(PROJECT / "src", self.root / "src",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(FIXTURES / "integration_sitecustomize.py.txt", self.root / "sitecustomize.py")
        shutil.copyfile(FIXTURES / "integration_huggingface_hub.py.txt", self.root / "huggingface_hub.py")
        self.set_scenario("normal")
        config = {
            "schema_version": 1, "production_enabled": True,
            "archive": {"mount_point": str(self.archive), "filesystem": "btrfs",
                        "uuid": UUID, "reserve_ratio": 0.001,
                        "download_space_multiplier": 2, "working_buffer_bytes": 1024},
        }
        self.write_json(self.root / "config/storage.json", config)
        self.write_json(self.root / "config/models.lock.json", {
            "schema_version": 1, "models": [
                {"repo_id": REPO, "revision": REV, "priority": 1, "enabled": True},
            ],
        })
        files = [{"path": name, "size": len(content),
                  "sha256": hashlib.sha256(content).hexdigest(), "blob_id": None}
                 for name, content in PAYLOADS.items()]
        self.write_json(self.root / "state/manifests" / REPO / REV / "manifest.json", {
            "schema_version": 1, "repo_id": REPO, "revision": REV,
            "files": files, "file_count": len(files),
            "total_bytes": sum(f["size"] for f in files),
        })
        (self.root / "payloads").mkdir()
        for filename, data in PAYLOADS.items():
            (self.root / "payloads" / filename).write_bytes(data)
        self.env = os.environ.copy()
        # Do not expose real tokens or real cache paths to the fixture.
        for key in list(self.env):
            if key.startswith(("HF_", "HUGGINGFACE_", "PYTHON")):
                self.env.pop(key)
        self.env.update({
            "ARCHIVE_TEST_ROOT": str(self.root),
            "PYTHONPATH": str(self.root),
            "HF_HOME": str(self.root / "hf-home"),
            "HF_HUB_OFFLINE": "1",
            "TMPDIR": str(self.root), "TEMP": str(self.root), "TMP": str(self.root),
        })

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def set_scenario(self, mode):
        (self.root / "scenario").write_text(mode, encoding="utf-8")
        (self.root / "active-worker.json").unlink(missing_ok=True)

    def command(self, *args):
        return [sys.executable, "-m", "src.acquisition", REPO, "--production", *args]

    def execute(self, *, expected=0, args=("--execute",)):
        result = subprocess.run(
            self.command(*args), cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=25,
        )
        self.assertEqual(result.returncode, expected, result.stdout)
        return result.stdout

    def rows(self):
        with sqlite3.connect(self.database) as connection:
            return {row[0]: row[1:] for row in connection.execute(
                "SELECT path, status, attempts, sha256 FROM files"
            )}

    def events(self):
        path = self.root / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def assert_verified(self, filename):
        self.assertEqual(self.rows()[filename][0], "verified")
        self.assertEqual(self.rows()[filename][2], hashlib.sha256(PAYLOADS[filename]).hexdigest())
        self.assertEqual((self.repo_path / filename).read_bytes(), PAYLOADS[filename])

    def assert_control_clean(self):
        self.assertEqual(list((self.root / "state").glob("worker-*")), [])

    @staticmethod
    def running(pid):
        # Zombies are not running; PID 1 may defer reaping an orphan.
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            return state != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    def assert_worker_stopped(self):
        info = json.loads((self.root / "active-worker.json").read_text())
        deadline = time.monotonic() + 3
        while self.running(info["pid"]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.running(info["pid"]), info)
        if "descendant_pid" in info:
            self.assertFalse(self.running(info["descendant_pid"]), info)

    def test_actual_cli_download_verify_and_reuse(self):
        out = self.execute()
        self.assertIn("Repository verified: True", out)
        for name in PAYLOADS:
            self.assert_verified(name)
        self.assertEqual(len(self.events()), 2)
        self.execute()
        self.assertEqual(len(self.events()), 2)
        self.assertFalse((self.root / "state/acquisition.sqlite3").exists())
        self.assert_control_clean()

    def test_hot_download_pauses_and_resumes(self):
        self.set_scenario("hot-download")
        self.execute(expected=75)
        self.assertEqual(self.rows()["config.json"][0], "paused")
        self.assertEqual(self.rows()["weights.bin"][0], "pending")
        self.assert_worker_stopped()
        self.assert_control_clean()
        self.set_scenario("normal")
        self.execute()
        self.assert_verified("config.json")
        self.assert_verified("weights.bin")
        self.assertTrue(self.events()[1]["force"])
        self.assertEqual(self.rows()["config.json"][1], 2)

    def test_hot_verification_pauses_then_reuses_download(self):
        self.set_scenario("hot-verify")
        self.execute(expected=75)
        self.assertEqual(self.rows()["config.json"][0], "paused")
        self.assertEqual(self.rows()["weights.bin"][0], "pending")
        self.assert_worker_stopped()
        self.assert_control_clean()
        self.set_scenario("normal")
        self.execute()
        self.assert_verified("config.json")
        self.assertEqual(self.rows()["config.json"][1], 1)
        self.assertEqual([event["file"] for event in self.events()], list(PAYLOADS))

    def test_thermal_shutdown_stops_worker_and_descendant(self):
        self.set_scenario("hot-descendant")
        self.execute(expected=75)
        self.assertEqual(self.rows()["config.json"][0], "paused")
        self.assert_worker_stopped()
        self.assert_control_clean()

    def test_mount_loss_stops_worker(self):
        self.set_scenario("unmount")
        self.execute(expected=75)
        self.assertEqual(self.rows()["config.json"][0], "paused")
        self.assertEqual(self.rows()["weights.bin"][0], "pending")
        self.assert_worker_stopped()
        self.assert_control_clean()

    def test_transient_failure_retries_through_worker_protocol(self):
        self.set_scenario("transient")
        self.execute()
        self.assert_verified("config.json")
        self.assertEqual(self.rows()["config.json"][1], 2)
        self.assertEqual(len(self.events()), 3)

    def test_permanent_failure_stops_repository(self):
        self.set_scenario("permanent")
        self.execute(expected=1)
        self.assertEqual(self.rows()["config.json"][0], "failed")
        self.assertEqual(self.rows()["weights.bin"][0], "pending")
        self.assertEqual(len(self.events()), 1)
        self.assert_control_clean()

    def test_bad_preflights_never_create_database(self):
        for scenario in ("wrong-uuid", "stale", "no-heartbeat"):
            with self.subTest(scenario=scenario):
                self.set_scenario(scenario)
                self.execute(expected=1)
                self.assertFalse(self.database.exists())
                self.assertEqual(self.events(), [])
                self.assertEqual(list(self.archive.iterdir()), [])

    def interrupted(self, mode, sig, expected):
        self.set_scenario(mode)
        with subprocess.Popen(
            self.command("--execute"), cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as parent:
            try:
                deadline = time.monotonic() + 10
                marker = self.root / "active-worker.json"
                while not marker.exists() and parent.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(marker.exists(), "Worker did not start")
                parent.send_signal(sig)
                out, _ = parent.communicate(timeout=10)
                self.assertEqual(parent.returncode, expected, out)
                self.assert_worker_stopped()
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.communicate(timeout=10)
                # Bound cleanup even if parent-death protection regresses.
                marker = self.root / "active-worker.json"
                if marker.exists():
                    pid = json.loads(marker.read_text())["pid"]
                    if self.running(pid):
                        os.kill(pid, signal.SIGKILL)

    def test_operator_sigterm_stops_and_persists_pause(self):
        self.interrupted("operator-stop", signal.SIGTERM, 130)
        self.assertEqual(self.rows()["config.json"][0], "paused")
        self.assert_control_clean()

    def test_parent_sigkill_stops_direct_worker_and_restart_recovers(self):
        self.interrupted("parent-kill", signal.SIGKILL, -signal.SIGKILL)
        self.assertEqual(self.rows()["config.json"][0], "downloading")
        self.set_scenario("normal")
        self.execute()
        self.assert_verified("config.json")
        self.assert_verified("weights.bin")


if __name__ == "__main__":
    unittest.main()
