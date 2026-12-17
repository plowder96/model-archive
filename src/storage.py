import argparse
import json
import math
import os
import shutil
import subprocess

from pathlib import Path
from uuid import UUID


# -------------------------------------------
# Configuration
# -------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STORAGE_CONFIG = (
    PROJECT_ROOT / "config" / "storage.json"
)

FINDMNT = "/usr/bin/findmnt"

ARCHIVE_DIRECTORIES = (
    "models",
    "manifests",
    "checksums",
    "cache",
    "tmp",
    "backups",
)


# -------------------------------------------
# Storage exceptions
# -------------------------------------------

class StorageSafetyError(RuntimeError):
    pass


# -------------------------------------------
# Configuration loading
# -------------------------------------------

def load_storage_config(
    path: Path = STORAGE_CONFIG,
) -> dict:

    config = json.loads(
        path.read_text(encoding="utf-8")
    )

    if config.get("schema_version") != 1:
        raise StorageSafetyError(
            "Unsupported storage configuration schema"
        )

    archive = config["archive"]

    mount = Path(archive["mount_point"])

    if not mount.is_absolute() or mount == Path("/"):
        raise StorageSafetyError(
            "Invalid archive mount point"
        )

    if archive["filesystem"] != "btrfs":
        raise StorageSafetyError(
            "Expected Btrfs archive filesystem"
        )

    ratio = archive["reserve_ratio"]

    if (
        type(ratio) not in (int, float)
        or not 0 < ratio < 1
    ):
        raise StorageSafetyError(
            "Invalid reserve ratio"
        )

    multiplier = archive["download_space_multiplier"]

    if (
        type(multiplier) is not int
        or multiplier < 1
    ):
        raise StorageSafetyError(
            "Invalid download space multiplier"
        )

    buffer = archive["working_buffer_bytes"]

    if type(buffer) is not int or buffer < 0:
        raise StorageSafetyError(
            "Invalid working-space buffer"
        )

    return config


# -------------------------------------------
# Production configuration validation
# -------------------------------------------

def validate_production_config(
    config: dict,
) -> None:

    if config.get("production_enabled") is not True:
        raise StorageSafetyError(
            "Production acquisition is disabled"
        )

    validate_archive_uuid(config)


def validate_archive_uuid(config: dict) -> None:

    uuid = config["archive"].get("uuid")

    if not isinstance(uuid, str):
        raise StorageSafetyError(
            "Archive filesystem UUID is not configured"
        )

    try:
        UUID(uuid)

    except ValueError as exc:

        raise StorageSafetyError(
            "Invalid archive filesystem UUID"
        ) from exc


# -------------------------------------------
# Mount information retrieval
# -------------------------------------------

def read_mount_info(
    mount_point: Path,
) -> dict:

    try:

        result = subprocess.run(
            [
                FINDMNT,
                "--json",
                "--mountpoint",
                str(mount_point),
                "--output",
                "TARGET,SOURCE,FSTYPE,UUID,OPTIONS",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    except (OSError, subprocess.TimeoutExpired) as exc:

        raise StorageSafetyError(
            "Unable to inspect archive mount"
        ) from exc

    if result.returncode != 0:

        raise StorageSafetyError(
            f"Archive is not mounted: {mount_point}"
        )

    try:

        data = json.loads(result.stdout)
        filesystems = data["filesystems"]

        if len(filesystems) != 1:
            raise ValueError("Ambiguous mount")

        return filesystems[0]

    except (ValueError, KeyError, TypeError) as exc:

        raise StorageSafetyError(
            "Invalid mount inspection result"
        ) from exc


# -------------------------------------------
# Archive mount validation
# -------------------------------------------

def validate_archive_mount(
    config: dict,
) -> Path:

    validate_production_config(config)
    return inspect_archive_mount(config)


def inspect_archive_mount(config: dict) -> Path:
    """Read-only mount inspection, independent of the execution gate."""

    validate_archive_uuid(config)

    archive = config["archive"]

    mount_point = Path(
        archive["mount_point"]
    )

    if mount_point.is_symlink():

        raise StorageSafetyError(
            "Archive mount cannot be a symbolic link"
        )

    if not mount_point.is_dir():

        raise StorageSafetyError(
            "Archive mount directory is missing"
        )

    if not os.path.ismount(mount_point):

        raise StorageSafetyError(
            "Archive path is not a mount point"
        )

    mount_info = read_mount_info(
        mount_point
    )

    if mount_info.get("target") != str(mount_point):

        raise StorageSafetyError(
            "Unexpected archive mount target"
        )

    if mount_info.get("fstype") != archive["filesystem"]:

        raise StorageSafetyError(
            "Unexpected archive filesystem type"
        )

    actual_uuid = mount_info.get("uuid") or ""

    if actual_uuid.lower() != archive["uuid"].lower():

        raise StorageSafetyError(
            "Archive filesystem UUID mismatch"
        )

    options = set(
        (mount_info.get("options") or "").split(",")
    )

    if "ro" in options or "rw" not in options:

        raise StorageSafetyError(
            "Archive filesystem is not writable"
        )

    if not os.access(
        mount_point,
        os.W_OK | os.X_OK,
    ):

        raise StorageSafetyError(
            "Archive directory is not writable"
        )

    return mount_point


# -------------------------------------------
# Destination validation
# -------------------------------------------

def validate_archive_path(
    mount_point: Path,
    destination: Path,
) -> Path:

    root = mount_point.resolve()
    resolved = destination.resolve()

    if not resolved.is_relative_to(root):

        raise StorageSafetyError(
            "Destination lies outside archive"
        )

    # Reject symbolic links within the destination
    # path, even if they resolve inside the archive.

    try:

        relative = destination.relative_to(
            mount_point
        )

    except ValueError as exc:

        raise StorageSafetyError(
            "Invalid archive destination"
        ) from exc

    current = mount_point

    for part in relative.parts:

        if part == "..":
            raise StorageSafetyError(
                "Invalid archive path component"
            )

        current = current / part

        if current.is_symlink():

            raise StorageSafetyError(
                f"Symbolic link in archive path: {current}"
            )

    # Check the nearest existing ancestor.

    existing = resolved

    while not existing.exists():

        existing = existing.parent

    if existing.stat().st_dev != root.stat().st_dev:

        raise StorageSafetyError(
            "Destination is on another filesystem"
        )

    return resolved


# -------------------------------------------
# Capacity calculations
# -------------------------------------------

def calculate_required_space(
    config: dict,
    total_bytes: int,
    file_bytes: int,
) -> dict:

    if type(file_bytes) is not int or file_bytes < 0:

        raise StorageSafetyError(
            "Invalid expected file size"
        )

    if type(total_bytes) is not int or total_bytes <= 0:

        raise StorageSafetyError(
            "Invalid filesystem capacity"
        )

    archive = config["archive"]

    reserve_bytes = math.ceil(
        total_bytes * archive["reserve_ratio"]
    )

    transfer_bytes = (
        file_bytes
        * archive["download_space_multiplier"]
    )

    buffer_bytes = archive["working_buffer_bytes"]

    required_bytes = (
        reserve_bytes
        + transfer_bytes
        + buffer_bytes
    )

    return {
        "reserve_bytes": reserve_bytes,
        "transfer_bytes": transfer_bytes,
        "buffer_bytes": buffer_bytes,
        "required_bytes": required_bytes,
    }


# -------------------------------------------
# Storage capacity validation
# -------------------------------------------

def validate_capacity(
    config: dict,
    mount_point: Path,
    file_bytes: int,
) -> dict:

    usage = shutil.disk_usage(mount_point)

    requirements = calculate_required_space(
        config,
        usage.total,
        file_bytes,
    )

    requirements["total_bytes"] = usage.total
    requirements["used_bytes"] = usage.used
    requirements["free_bytes"] = usage.free

    if usage.free < requirements["required_bytes"]:

        raise StorageSafetyError(
            "Insufficient archive space: "
            f"available={usage.free:,}, "
            f"required={requirements['required_bytes']:,}"
        )

    return requirements


# -------------------------------------------
# Production directory initialization
# -------------------------------------------

def initialize_archive_directories(
    config: dict,
) -> Path:

    mount_point = validate_archive_mount(config)

    for name in ARCHIVE_DIRECTORIES:

        validate_archive_mount(config)

        destination = mount_point / name

        validate_archive_path(
            mount_point,
            destination,
        )

        destination.mkdir(
            parents=False,
            exist_ok=True,
        )

        validate_archive_path(
            mount_point,
            destination,
        )

    return mount_point


# -------------------------------------------
# Integrated storage guard
# -------------------------------------------

def validate_storage(
    config: dict,
    file_bytes: int,
    destination: Path | None = None,
) -> dict:

    mount_point = validate_archive_mount(config)

    if destination is not None:

        validate_archive_path(
            mount_point,
            destination,
        )

    capacity = validate_capacity(
        config,
        mount_point,
        file_bytes,
    )

    return {
        "mount_point": str(mount_point),
        "filesystem": config["archive"]["filesystem"],
        "uuid": config["archive"]["uuid"],
        **capacity,
    }


# -------------------------------------------
# Command-line interface
# -------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Validate production archive storage"
    )

    parser.add_argument(
        "--file-bytes",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--initialize",
        action="store_true",
    )

    args = parser.parse_args()

    try:

        config = load_storage_config()

        report = validate_storage(
            config,
            args.file_bytes,
        )

        if args.initialize:

            initialize_archive_directories(
                config
            )

        print(json.dumps(report, indent=2))
        print("\nStorage validation passed")

    except StorageSafetyError as exc:

        print(f"STORAGE SAFETY ERROR: {exc}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
