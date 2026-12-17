"""Production path planning and read-only safety preflight (G.4.2–G.4.3).

No production writes, downloads, directory creation or database opening
are performed here. Execution will be connected in the next phase.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from src.storage import (
    PROJECT_ROOT,
    StorageSafetyError,
    inspect_archive_mount,
    validate_archive_path,
    validate_capacity,
    validate_production_config,
)
from src.thermal import validate_thermal


@dataclass(frozen=True)
class ProductionPaths:
    mount: Path
    repository: Path
    hub_cache: Path
    xet_cache: Path
    assets_cache: Path
    temporary: Path
    database: Path

    @classmethod
    def from_model(cls, config: dict, model: dict) -> "ProductionPaths":
        mount = Path(config["archive"]["mount_point"])
        repo_id = model["repo_id"]
        revision = model["revision"]

        # Validate independently of the caller; do not trust path components.
        if (
            not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id)
            or any(part in {".", ".."} for part in repo_id.split("/"))
            or not re.fullmatch(r"[0-9a-f]{40}", revision)
        ):
            raise ValueError("Invalid locked repository or revision")

        return cls(
            mount=mount,
            repository=mount / "models" / repo_id / revision,
            hub_cache=mount / "cache" / "hub",
            xet_cache=mount / "cache" / "xet",
            assets_cache=mount / "cache" / "assets",
            temporary=mount / "tmp",
            database=PROJECT_ROOT / "state" / "production.sqlite3",
        )

    def archive_directories(self) -> tuple[Path, ...]:
        return (
            self.repository,
            self.repository / ".cache",
            self.repository / ".cache" / "huggingface",
            self.hub_cache,
            self.xet_cache,
            self.assets_cache,
            self.temporary,
        )

    def describe(self) -> dict:
        return {
            name: str(getattr(self, name))
            for name in self.__dataclass_fields__
        }


def validate_directory_path(mount: Path, path: Path) -> None:
    resolved = validate_archive_path(mount, path)

    # A path can be safe yet non-writable or blocked by a regular file.
    existing = resolved
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir() or not os.access(existing, os.W_OK | os.X_OK):
        raise StorageSafetyError(f"Invalid or unwritable directory: {path}")


def validate_file_destination(mount: Path, repository: Path, filename: str) -> None:
    if (
        not filename
        or any(part in {"", ".", ".."} for part in filename.split("/"))
        or filename.split("/")[0] == ".cache"
        or "\\" in filename
        or "\x00" in filename
    ):
        raise StorageSafetyError("Unsafe manifest file path")

    path = repository / filename
    validate_directory_path(mount, path.parent)
    validate_archive_path(mount, path)
    if path.exists() and not path.is_file():
        raise StorageSafetyError(f"Invalid file destination: {path}")


def inspect_preflight(config: dict, model: dict, files: list[dict]) -> dict:
    """Report physical readiness, even while production is disabled.

    This is intentionally read-only. Never use this function alone to
    authorize execution; use validate_preflight for that purpose.
    """
    paths = ProductionPaths.from_model(config, model)
    mount = inspect_archive_mount(config)

    if not files:
        raise StorageSafetyError("No files selected")

    for path in paths.archive_directories():
        validate_directory_path(mount, path)

    for file in files:
        if type(file["size"]) is not int or file["size"] < 0:
            raise StorageSafetyError("Invalid expected file size")
        validate_file_destination(mount, paths.repository, file["path"])

    total = sum(file["size"] for file in files)
    largest = max(file["size"] for file in files)

    # Existing G.2 rules apply per transfer. This does not assume
    # all files are downloaded simultaneously.
    capacity = validate_capacity(config, mount, largest)
    thermal = validate_thermal(starting=True)

    # Planning estimate: full selected payload plus temporary overhead
    # for the largest file. Existing verified files are not deducted.
    # Actual free space must be checked again during each transfer.
    multiplier = config["archive"]["download_space_multiplier"]
    batch_required = (
        capacity["reserve_bytes"]
        + capacity["buffer_bytes"]
        + total
        + largest * (multiplier - 1)
    )

    return {
        "production_enabled": config.get("production_enabled") is True,
        "paths": paths.describe(),
        "selection": {
            "files": len(files),
            "total_bytes": total,
            "largest_file_bytes": largest,
        },
        "capacity": capacity,
        "batch_estimated_required_bytes": batch_required,
        "batch_estimate_fits": capacity["free_bytes"] >= batch_required,
        "thermal": thermal,
    }


def validate_preflight(config: dict, model: dict, files: list[dict]) -> dict:
    """Strict safety gate for future production execution."""
    validate_production_config(config)
    report = inspect_preflight(config, model, files)
    if not report["batch_estimate_fits"]:
        raise StorageSafetyError("Insufficient estimated space for selection")
    return report
