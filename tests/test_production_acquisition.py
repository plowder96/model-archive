"""Production state transitions with simulated worker operations."""

import hashlib
import signal
import tempfile
import types
import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, patch

from src import production_acquisition as acquisition
from src import production_runtime as runtime
from src import production_worker as worker
from src.production import ProductionPaths
from src.state import AcquisitionState
from src.storage import StorageSafetyError
from src.supervisor import SafetyShutdown, WorkerError

MODEL = {"repo_id": "test/model", "revision": "a" * 40}
PAYLOAD = b"sample weights"
FILE = {"path": "weights", "size": len(PAYLOAD), "sha256": hashlib.sha256(PAYLOAD).hexdigest()}
OTHER = {**FILE, "path": "second"}
MANIFEST = {"files": [FILE, OTHER]}


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.database = root / "production.sqlite3"
        self.config = {"archive": {"mount_point": str(root / "archive")}}
        self.paths = ProductionPaths.from_model(self.config, MODEL)
        self.paths.repository.mkdir(parents=True)
        self.runner = self.start_patch(acquisition, "run_file_worker", side_effect=self.successful_worker)
        self.guard = self.start_patch(acquisition, "runtime_check", return_value=self.paths)
        self.wait = self.start_patch(acquisition, "guarded_wait")
        self.preflight = self.start_patch(acquisition, "validate_preflight")
        self.start_patch(acquisition.ProductionPaths, "from_model", return_value=self.paths_with_database())
        self.state = AcquisitionState(self.database)
        self.addCleanup(self.state.close)
        self.state.register_files(MODEL, MANIFEST["files"])

    def paths_with_database(self):
        from dataclasses import replace
        return replace(self.paths, database=self.database)

    def start_patch(self, obj, name, **kwargs):
        patcher = patch.object(obj, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def successful_worker(self, config, model, file, operation, **kwargs):
        if operation == "download":
            (self.paths.repository / file["path"]).write_bytes(PAYLOAD)
            return {"operation": operation}
        return {"sha256": file["sha256"]}

    def acquire(self, file=FILE):
        return acquisition.acquire_production_file(self.state, self.config, MODEL, file)

    def row(self, file=FILE):
        return self.state.get_file(MODEL, file["path"])

    def test_download_then_verify_and_store_hash(self):
        self.assertTrue(self.acquire())
        self.assertEqual([call.args[3] for call in self.runner.call_args_list], ["download", "verify"])
        row = self.row()
        self.assertEqual(row["status"], "verified")
        self.assertEqual(row["sha256"], FILE["sha256"])
        self.assertEqual(row["attempts"], 1)

    def test_existing_file_is_reverified_without_download(self):
        (self.paths.repository / FILE["path"]).write_bytes(PAYLOAD)
        self.assertTrue(self.acquire())
        self.assertEqual([call.args[3] for call in self.runner.call_args_list], ["verify"])
        self.assertEqual(self.row()["attempts"], 0)

    def test_existing_corrupt_file_forces_download(self):
        (self.paths.repository / FILE["path"]).write_bytes(b"bad")
        self.runner.side_effect = [
            runtime.WorkerOperationError("integrity"), {}, {"sha256": FILE["sha256"]},
        ]
        self.assertTrue(self.acquire())
        self.assertTrue(self.runner.call_args_list[1].kwargs["force_download"])

    def test_safety_shutdown_persists_and_stops_repository(self):
        self.runner.side_effect = SafetyShutdown("Simulated unsafe condition")
        with self.assertRaises(SafetyShutdown):
            acquisition.acquire_production_repository(self.state, self.config, MODEL, MANIFEST, [FILE, OTHER])
        self.assertEqual(self.row()["status"], "paused")
        self.assertEqual(self.row(OTHER)["status"], "pending")
        self.runner.assert_called_once()
        with AcquisitionState(self.database) as reopened:
            self.assertEqual(reopened.get_file(MODEL, FILE["path"])["status"], "paused")

    def test_resume_after_download_interrupted(self):
        self.runner.side_effect = SafetyShutdown("Simulated unsafe condition")
        with self.assertRaises(SafetyShutdown):
            self.acquire()
        self.runner.side_effect = self.successful_worker
        self.assertTrue(self.acquire())
        self.assertEqual(self.row()["status"], "verified")
        self.assertEqual(self.row()["attempts"], 2)

    def test_resume_after_verification_interrupted(self):
        def stop_during_verify(config, model, file, operation, **kwargs):
            if operation == "verify":
                raise SafetyShutdown("Simulated unsafe condition")
            return self.successful_worker(config, model, file, operation, **kwargs)
        self.runner.side_effect = stop_during_verify
        with self.assertRaises(SafetyShutdown):
            self.acquire()
        self.runner.reset_mock()
        self.runner.side_effect = self.successful_worker
        self.assertTrue(self.acquire())
        self.assertEqual([call.args[3] for call in self.runner.call_args_list], ["verify"])
        self.assertEqual(self.row()["attempts"], 1)

    def test_keyboard_interrupt_pauses(self):
        self.runner.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.acquire()
        self.assertEqual(self.row()["status"], "paused")

    def test_transient_retry(self):
        self.runner.side_effect = [runtime.WorkerOperationError("transient"), {}, {"sha256": FILE["sha256"]}]
        self.assertTrue(self.acquire())
        self.assertEqual(self.row()["attempts"], 2)
        self.wait.assert_called_once_with(self.config, MODEL, FILE, 5)

    def test_integrity_retry_forces_fresh_download(self):
        self.runner.side_effect = [{}, runtime.WorkerOperationError("integrity"), {}, {"sha256": FILE["sha256"]}]
        self.assertTrue(self.acquire())
        self.assertTrue(self.runner.call_args_list[2].kwargs["force_download"])

    def test_retry_limit_and_backoff(self):
        self.runner.side_effect = runtime.WorkerOperationError("transient")
        self.assertFalse(self.acquire())
        self.assertEqual(self.row()["status"], "failed")
        self.assertEqual(self.row()["attempts"], 3)
        self.assertEqual([c.args[-1] for c in self.wait.call_args_list], [5, 10])

    def test_permanent_error_does_not_retry(self):
        self.runner.side_effect = runtime.WorkerOperationError("permanent")
        self.assertFalse(self.acquire())
        self.assertEqual(self.row()["attempts"], 1)
        self.wait.assert_not_called()

    def test_unclassified_worker_error_does_not_retry(self):
        self.runner.side_effect = WorkerError("Unexpected failure")
        self.assertFalse(self.acquire())
        self.assertEqual(self.row()["error"], "worker_failure")
        self.wait.assert_not_called()

    def test_backoff_safety_interruption_pauses(self):
        self.runner.side_effect = runtime.WorkerOperationError("transient")
        self.wait.side_effect = SafetyShutdown("Unsafe during backoff")
        with self.assertRaises(SafetyShutdown):
            self.acquire()
        self.assertEqual(self.row()["status"], "paused")

    def test_missing_source_hash_is_not_downloaded(self):
        bad = {**FILE, "sha256": None}
        self.assertFalse(self.acquire(bad))
        self.runner.assert_not_called()
        self.assertEqual(self.row()["status"], "failed")

    def test_preflight_rejection_does_not_open_state(self):
        self.preflight.side_effect = StorageSafetyError("Production disabled")
        with patch.object(acquisition, "AcquisitionState") as database:
            with self.assertRaises(StorageSafetyError):
                acquisition.execute_production(self.config, MODEL, MANIFEST, [FILE])
            database.assert_not_called()

    def test_execute_production_uses_production_database(self):
        success, summary = acquisition.execute_production(self.config, MODEL, MANIFEST, [FILE])
        self.assertTrue(success)
        self.assertEqual(summary["verified_files"], 1)
        self.assertEqual(summary["statuses"]["pending"], 1)

    def test_missing_database_status_does_not_create_it(self):
        from dataclasses import replace
        missing = self.database.parent / "missing.sqlite3"
        acquisition.ProductionPaths.from_model.return_value = replace(self.paths, database=missing)
        self.assertIsNone(acquisition.production_status(self.config, MODEL))
        self.assertFalse(missing.exists())


class ProtocolTests(unittest.TestCase):
    def test_error_result_is_classified(self):
        result = {"operation": "download", "path": FILE["path"], "error_kind": "transient"}
        with self.assertRaises(runtime.WorkerOperationError) as cm:
            runtime.decode_result("download", FILE, result)
        self.assertEqual(cm.exception.kind, "transient")

    def test_safety_result_is_not_retryable_worker_error(self):
        result = {"operation": "verify", "path": FILE["path"], "error_kind": "safety"}
        with self.assertRaises(SafetyShutdown):
            runtime.decode_result("verify", FILE, result)

    def test_malformed_error_result_rejected(self):
        with self.assertRaises(WorkerError):
            runtime.decode_result("download", FILE, {"error_kind": "transient", "path": "wrong"})

    def test_classification(self):
        verification = types.ModuleType("src.verification")
        verification.VerificationError = type("VerificationError", (Exception,), {})
        with patch.dict(sys.modules, {"src.verification": verification}):
            self.assertEqual(worker.classify_failure(verification.VerificationError()), "integrity")
            self.assertEqual(worker.classify_failure(ConnectionError()), "transient")
            self.assertEqual(worker.classify_failure(StorageSafetyError()), "safety")
            self.assertEqual(worker.classify_failure(ValueError()), "permanent")
            for status, expected in [(429, "transient"), (503, "transient"), (403, "permanent")]:
                error = RuntimeError()
                error.response = types.SimpleNamespace(status_code=status)
                self.assertEqual(worker.classify_failure(error), expected)

    def test_signal_handlers_restored(self):
        old = signal.getsignal(signal.SIGTERM)
        with acquisition.cooperative_shutdown():
            self.assertNotEqual(signal.getsignal(signal.SIGTERM), old)
            with self.assertRaises(KeyboardInterrupt):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(signal.getsignal(signal.SIGTERM), old)

    def test_parent_pid_race_rejected(self):
        libc = Mock()
        libc.prctl.return_value = 0
        with patch.object(worker.ctypes, "CDLL", return_value=libc), patch.object(worker.os, "getppid", return_value=99):
            with self.assertRaisesRegex(RuntimeError, "parent"):
                worker.arm_parent_death(1234)
        libc.prctl.assert_called_once_with(1, signal.SIGKILL, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
