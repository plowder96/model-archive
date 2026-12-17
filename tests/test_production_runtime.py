"""G.4.4 tests: mock hardware/network, exercise the production worker protocol."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from src import production_runtime as runtime
from src import production_worker as worker
from src.production import ProductionPaths
from src.storage import StorageSafetyError
from src.supervisor import SafetyShutdown, WorkerError
from src.thermal import ThermalSafetyError

MODEL = {"repo_id": "test/model", "revision": "a" * 40}
CONTENT = b"test model weights"
FILE = {
    "path": "model.safetensors", "size": len(CONTENT),
    "sha256": hashlib.sha256(CONTENT).hexdigest(),
}
DOWNLOAD = {"operation": "download", "path": FILE["path"], "size": FILE["size"]}
VERIFIED = {
    **DOWNLOAD, "operation": "verify", "source_verified": True,
    "sha256": FILE["sha256"],
}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.mount = base / "archive"
        self.mount.mkdir()
        self.control = base / "state"
        self.config = {
            "schema_version": 1, "production_enabled": True,
            "archive": {
                "mount_point": str(self.mount), "filesystem": "btrfs",
                "uuid": "12345678-1234-1234-1234-123456789abc",
                "reserve_ratio": .1, "download_space_multiplier": 2,
                "working_buffer_bytes": 100,
            },
        }
        self.paths = ProductionPaths.from_model(self.config, MODEL)
        self.caps = self.start_patch(runtime, "validate_capacity")
        self.thermal = self.start_patch(runtime, "validate_thermal")
        self.disk = self.start_patch(
            runtime, "validate_archive_mount", return_value=self.mount,
        )
        self.load = self.start_patch(
            runtime, "load_storage_config", return_value=self.config,
        )
        self.start_patch(runtime, "CONTROL_ROOT", self.control)

    def start_patch(self, obj, name, *args, **kwargs):
        patcher = patch.object(obj, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def result_writer(self, expected_operation, result):
        def fake_run(command, safety_check, *, env):
            self.assertEqual(command[:3], [sys.executable, "-m", "src.production_worker"])
            request = Path(command[3])
            data = json.loads(request.read_text())
            self.assertEqual(data["operation"], expected_operation)
            self.assertEqual(data["file"], FILE)
            self.assertEqual(env["HF_HUB_CACHE"], str(self.paths.hub_cache))
            self.assertEqual(env["TMPDIR"], str(self.paths.temporary))
            safety_check()
            (request.parent / "response.json").write_text(json.dumps(result))
            return 0
        return fake_run

    def test_environment_overrides_development_paths(self):
        with patch.dict(os.environ, {
            "HF_HUB_CACHE": "/dev/test", "TMPDIR": "/dev/tmp",
            "HF_TOKEN": "not-a-real-token",
        }):
            env = runtime.worker_environment(self.paths)
        self.assertEqual(env["HF_XET_CACHE"], str(self.paths.xet_cache))
        self.assertEqual(env["HF_HUB_CACHE"], str(self.paths.hub_cache))
        self.assertEqual(env["TMPDIR"], str(self.paths.temporary))
        self.assertEqual(env["HF_TOKEN"], "not-a-real-token")

    def test_configuration_change_fails(self):
        self.load.return_value = {**self.config, "production_enabled": False}
        with self.assertRaises(StorageSafetyError):
            runtime.runtime_check(self.config, MODEL, FILE)

    def test_disabled_mount_guard_prevents_worker(self):
        self.disk.side_effect = StorageSafetyError("Production disabled")
        supervisor = self.start_patch(runtime, "run_supervised")
        with self.assertRaises(SafetyShutdown):
            runtime.run_file_worker(self.config, MODEL, FILE, "download")
        supervisor.assert_not_called()
        self.assertFalse(self.control.exists())
        self.assertEqual(list(self.mount.iterdir()), [])

    def test_unsafe_temperature_prevents_worker(self):
        self.thermal.side_effect = ThermalSafetyError("Too hot")
        supervisor = self.start_patch(runtime, "run_supervised")
        with self.assertRaises(SafetyShutdown):
            runtime.run_file_worker(self.config, MODEL, FILE, "download")
        supervisor.assert_not_called()

    def test_download_worker_protocol(self):
        self.start_patch(runtime, "run_supervised", side_effect=self.result_writer("download", DOWNLOAD))
        self.assertEqual(runtime.run_file_worker(self.config, MODEL, FILE, "download"), DOWNLOAD)
        self.caps.assert_any_call(self.config, self.mount, FILE["size"])
        self.caps.assert_any_call(self.config, self.mount, 0)
        self.thermal.assert_any_call(starting=True)
        self.assertTrue(self.paths.hub_cache.is_dir())
        self.assertEqual(list(self.control.iterdir()), [])

    def test_verification_worker_protocol(self):
        self.start_patch(runtime, "run_supervised", side_effect=self.result_writer("verify", VERIFIED))
        self.assertEqual(runtime.run_file_worker(self.config, MODEL, FILE, "verify"), VERIFIED)
        self.assertFalse(self.paths.repository.exists())
        self.assertEqual(list(self.control.iterdir()), [])

    def test_active_failure_propagates_and_cleans_control_files(self):
        def fail(command, safety_check, *, env):
            self.thermal.side_effect = ThermalSafetyError("Unsafe")
            try:
                safety_check()
            except ThermalSafetyError as exc:
                raise SafetyShutdown("Simulated active failure") from exc
        self.start_patch(runtime, "run_supervised", side_effect=fail)
        with self.assertRaises(SafetyShutdown):
            runtime.run_file_worker(self.config, MODEL, FILE, "verify")
        self.assertEqual(list(self.control.iterdir()), [])

    def test_missing_result_is_failure(self):
        self.start_patch(runtime, "run_supervised", return_value=0)
        with self.assertRaises(WorkerError):
            runtime.run_file_worker(self.config, MODEL, FILE, "verify")

    def test_nonverified_result_rejected(self):
        with self.assertRaises(WorkerError):
            runtime.validate_result("verify", FILE, {**VERIFIED, "source_verified": False})

    def test_incorrect_hash_rejected(self):
        with self.assertRaises(WorkerError):
            runtime.validate_result("verify", FILE, {**VERIFIED, "sha256": "b" * 64})

    def test_git_blob_result_requires_match(self):
        file = {**FILE, "sha256": None, "blob_id": "c" * 40}
        with self.assertRaises(WorkerError):
            runtime.validate_result("verify", file, {**VERIFIED, "git_blob_sha1": "d" * 40})
        result = {**VERIFIED, "git_blob_sha1": "c" * 40}
        self.assertEqual(runtime.validate_result("verify", file, result), result)

    def test_wrong_result_size_rejected(self):
        with self.assertRaises(WorkerError):
            runtime.validate_result("download", FILE, {**DOWNLOAD, "size": 0})

    def request(self, operation):
        return {
            "operation": operation, "config": self.config,
            "model": MODEL, "file": FILE, "force_download": False,
        }

    def fake_dependencies(self):
        # Replace only external worker operations, not the runtime protocol.
        downloader = types.ModuleType("src.downloader")
        downloader.load_locked_models = Mock(return_value=[MODEL])
        downloader.select_model = Mock(return_value=MODEL)
        downloader.load_manifest = Mock(return_value={"files": [FILE]})
        self.paths.repository.mkdir(parents=True, exist_ok=True)
        path = self.paths.repository / FILE["path"]
        path.write_bytes(CONTENT)
        downloader.download_file = Mock(return_value=path)
        verify = types.ModuleType("src.verification")
        verify.verify_file = Mock(return_value={
            "path": FILE["path"], "size": FILE["size"],
            "sha256": FILE["sha256"], "source_verified": True,
        })
        return downloader, verify

    def test_child_uses_production_destination(self):
        dl, verify = self.fake_dependencies()
        with patch.dict(sys.modules, {"src.downloader": dl, "src.verification": verify}), \
             patch.dict(os.environ, runtime.worker_environment(self.paths)):
            result = worker.execute_request(self.request("download"))
        self.assertEqual(result, DOWNLOAD)
        dl.download_file.assert_called_once_with(
            model=MODEL, file=FILE, destination=self.paths.repository, force_download=False,
        )

    def test_child_verifies_without_download(self):
        dl, verify = self.fake_dependencies()
        with patch.dict(sys.modules, {"src.downloader": dl, "src.verification": verify}), \
             patch.dict(os.environ, runtime.worker_environment(self.paths)):
            result = worker.execute_request(self.request("verify"))
        self.assertEqual(result, VERIFIED)
        dl.download_file.assert_not_called()
        verify.verify_file.assert_called_once_with(FILE, self.paths.repository)

    def test_child_rejects_incorrect_cache(self):
        env = runtime.worker_environment(self.paths)
        env["HF_XET_CACHE"] = "/wrong/cache"
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(RuntimeError, "HF_XET_CACHE"):
                worker.execute_request(self.request("download"))

    def test_child_rejects_changed_manifest(self):
        dl, verify = self.fake_dependencies()
        dl.load_manifest.return_value = {"files": []}
        with patch.dict(sys.modules, {"src.downloader": dl, "src.verification": verify}), \
             patch.dict(os.environ, runtime.worker_environment(self.paths)):
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                worker.execute_request(self.request("download"))
        dl.download_file.assert_not_called()


if __name__ == "__main__":
    unittest.main()
