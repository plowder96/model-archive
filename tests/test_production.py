"""Read-only production planning tests; no actual mount or network required."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import production, storage
from src.storage import StorageSafetyError
from src.thermal import ThermalSafetyError

MODEL = {"repo_id": "test/model", "revision": "a" * 40}
FILES = [{"path": "config.json", "size": 10},
         {"path": "nested/model.safetensors", "size": 30}]


class ProductionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mount = Path(tmp.name)
        self.config = {
            "schema_version": 1,
            "production_enabled": False,
            "archive": {
                "mount_point": str(self.mount),
                "filesystem": "btrfs",
                "uuid": "12345678-1234-1234-1234-123456789abc",
                "reserve_ratio": 0.10,
                "download_space_multiplier": 2,
                "working_buffer_bytes": 100,
            },
        }
        self.mount_info = {
            "target": str(self.mount),
            "uuid": self.config["archive"]["uuid"],
            "fstype": "btrfs",
            "options": "rw,noatime",
        }
        self.start_patch(storage.os.path, "ismount", return_value=True)
        self.start_patch(storage, "read_mount_info", return_value=self.mount_info)
        self.usage = self.start_patch(
            storage.shutil, "disk_usage",
            return_value=shutil._ntuple_diskusage(1000, 500, 500),
        )
        self.thermal = self.start_patch(
            production, "validate_thermal",
            return_value={"temperature_c": 37, "safe": True},
        )

    def start_patch(self, obj, name, **kwargs):
        patcher = patch.object(obj, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def inspect(self, files=FILES):
        return production.inspect_preflight(self.config, MODEL, files)

    def test_paths_are_separate_from_development(self):
        paths = production.ProductionPaths.from_model(self.config, MODEL)
        self.assertEqual(paths.repository, self.mount / "models/test/model" / ("a" * 40))
        self.assertEqual(paths.hub_cache, self.mount / "cache/hub")
        self.assertEqual(paths.xet_cache, self.mount / "cache/xet")
        self.assertEqual(paths.assets_cache, self.mount / "cache/assets")
        self.assertEqual(paths.temporary, self.mount / "tmp")
        self.assertEqual(paths.database.name, "production.sqlite3")

    def test_invalid_repository_rejected(self):
        with self.assertRaises(ValueError):
            production.ProductionPaths.from_model(
                self.config, {**MODEL, "repo_id": "../model"}
            )

    def test_mutable_revision_rejected(self):
        with self.assertRaises(ValueError):
            production.ProductionPaths.from_model(
                self.config, {**MODEL, "revision": "main"}
            )

    def test_disabled_inspection_is_read_only(self):
        report = self.inspect()
        self.assertFalse(report["production_enabled"])
        self.assertTrue(report["batch_estimate_fits"])
        self.assertEqual(list(self.mount.iterdir()), [])
        self.thermal.assert_called_once_with(starting=True)

    def test_strict_gate_rejects_disabled(self):
        with self.assertRaisesRegex(StorageSafetyError, "disabled"):
            production.validate_preflight(self.config, MODEL, FILES)
        self.thermal.assert_not_called()

    def test_original_storage_guard_still_rejects_disabled(self):
        with self.assertRaisesRegex(StorageSafetyError, "disabled"):
            storage.validate_archive_mount(self.config)

    def test_enabled_preflight_passes(self):
        self.config["production_enabled"] = True
        report = production.validate_preflight(self.config, MODEL, FILES)
        self.assertTrue(report["production_enabled"])

    def test_wrong_uuid_rejected_even_in_inspection(self):
        self.mount_info["uuid"] = "00000000-0000-0000-0000-000000000000"
        with self.assertRaisesRegex(StorageSafetyError, "UUID mismatch"):
            self.inspect()
        self.thermal.assert_not_called()

    def test_thermal_failure_propagates(self):
        self.thermal.side_effect = ThermalSafetyError("Stale heartbeat")
        with self.assertRaisesRegex(ThermalSafetyError, "Stale"):
            self.inspect()

    def test_symlink_cache_rejected(self):
        (self.mount / "cache").symlink_to(self.mount / "other")
        with self.assertRaises(StorageSafetyError):
            self.inspect()

    def test_symlink_file_parent_rejected(self):
        paths = production.ProductionPaths.from_model(self.config, MODEL)
        paths.repository.mkdir(parents=True)
        (paths.repository / "nested").symlink_to(self.mount)
        with self.assertRaises(StorageSafetyError):
            self.inspect()

    def test_file_path_traversal_rejected(self):
        with self.assertRaises(StorageSafetyError):
            self.inspect([{"path": "../bad", "size": 10}])

    def test_invalid_size_rejected(self):
        with self.assertRaises(StorageSafetyError):
            self.inspect([{"path": "file", "size": True}])

    def test_capacity_estimate(self):
        report = self.inspect()
        self.assertEqual(report["capacity"]["required_bytes"], 260)
        self.assertEqual(report["batch_estimated_required_bytes"], 270)
        self.assertEqual(report["selection"]["total_bytes"], 40)

    def test_per_file_capacity_failure(self):
        self.usage.return_value = shutil._ntuple_diskusage(1000, 750, 250)
        with self.assertRaisesRegex(StorageSafetyError, "Insufficient"):
            self.inspect()
        self.thermal.assert_not_called()

    def test_batch_capacity_failure(self):
        self.config["production_enabled"] = True
        self.usage.return_value = shutil._ntuple_diskusage(1000, 735, 265)
        self.assertFalse(self.inspect()["batch_estimate_fits"])
        with self.assertRaisesRegex(StorageSafetyError, "estimated"):
            production.validate_preflight(self.config, MODEL, FILES)


if __name__ == "__main__":
    unittest.main()
