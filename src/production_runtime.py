"""G.4.4: supervised single-file download and verification primitives.

Uses a small private JSON request/result protocol with the worker.
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from src.production import (
    ProductionPaths,
    validate_directory_path,
    validate_file_destination,
)
from src.storage import (
    PROJECT_ROOT,
    StorageSafetyError,
    load_storage_config,
    validate_archive_mount,
    validate_capacity,
)
from src.supervisor import SafetyShutdown, WorkerError, run_supervised
from src.thermal import validate_thermal

CONTROL_ROOT = PROJECT_ROOT / "state"
OPERATIONS = {"download", "verify"}
ERROR_KINDS = {"transient", "integrity", "permanent", "safety"}


class WorkerOperationError(WorkerError):
    """A classified failure reported by a completed worker."""

    def __init__(self, kind: str):
        if kind not in ERROR_KINDS:
            raise ValueError("Invalid worker error classification")
        self.kind = kind
        super().__init__(f"Worker reported {kind} failure")


def decode_result(operation: str, file: dict, result: dict) -> dict:
    if isinstance(result, dict) and "error_kind" in result:
        kind = result["error_kind"]
        if (result.get("operation") != operation
                or result.get("path") != file["path"]
                or not isinstance(kind, str) or kind not in ERROR_KINDS):
            raise WorkerError("Malformed worker error result")
        if kind == "safety":
            raise SafetyShutdown("Worker reported safety failure")
        raise WorkerOperationError(kind)
    return validate_result(operation, file, result)


def worker_environment(paths: ProductionPaths) -> dict[str, str]:
    """Bind download caches and temporary files before importing HF."""
    env = os.environ.copy()
    env.update({
        "HF_HUB_CACHE": str(paths.hub_cache),
        "HUGGINGFACE_HUB_CACHE": str(paths.hub_cache),
        "HF_XET_CACHE": str(paths.xet_cache),
        "HF_ASSETS_CACHE": str(paths.assets_cache),
        "HUGGINGFACE_ASSETS_CACHE": str(paths.assets_cache),
        "TMPDIR": str(paths.temporary),
        "TEMP": str(paths.temporary),
        "TMP": str(paths.temporary),
        "HF_XET_HIGH_PERFORMANCE": "0",
        "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    })
    return env


def runtime_check(
    config: dict, model: dict, file: dict, *, required_file_bytes: int = 0,
    starting: bool = False,
) -> ProductionPaths:
    """Fail closed if live configuration, storage or temperature changes."""
    if load_storage_config() != config:
        raise StorageSafetyError("Storage configuration changed during execution")
    mount = validate_archive_mount(config)
    paths = ProductionPaths.from_model(config, model)
    for path in paths.archive_directories():
        validate_directory_path(mount, path)
    validate_file_destination(mount, paths.repository, file["path"])
    validate_capacity(config, mount, required_file_bytes)
    validate_thermal(starting=starting)
    return paths


def prepare_directories(config: dict, model: dict, file: dict) -> ProductionPaths:
    """Create only validated directories on the mounted archive."""
    paths = runtime_check(config, model, file)
    for directory in paths.archive_directories():
        runtime_check(config, model, file)
        validate_directory_path(paths.mount, directory)
        directory.mkdir(parents=True, exist_ok=True)
        validate_directory_path(paths.mount, directory)
    return paths


def validate_result(operation: str, file: dict, result: dict) -> dict:
    if (
        not isinstance(result, dict)
        or result.get("operation") != operation
        or result.get("path") != file["path"]
        or type(result.get("size")) is not int
        or result["size"] != file["size"]
    ):
        raise WorkerError("Missing or invalid worker result")
    if operation == "verify":
        digest = result.get("sha256")
        if (
            result.get("source_verified") is not True
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or (file.get("sha256") and digest != file["sha256"])
            or (not file.get("sha256")
                and (not file.get("blob_id")
                     or result.get("git_blob_sha1") != file["blob_id"]))
        ):
            raise WorkerError("Worker did not establish source integrity")
    return result


def run_file_worker(
    config: dict, model: dict, file: dict, operation: str, *,
    force_download: bool = False, starting: bool = True,
) -> dict:
    """Run one download or hash operation under the common supervisor.

    A completed worker is not accepted until safety and result checks pass.
    The caller owns database transitions and the overall acquisition lock.
    """
    if operation not in OPERATIONS:
        raise ValueError("Unknown worker operation")
    if force_download and operation != "download":
        raise ValueError("Force applies only to downloads")
    size = file["size"]
    if type(size) is not int or size < 0:
        raise ValueError("Invalid file size")
    required = size if operation == "download" else 0

    # Capacity for the complete transfer is reserved before starting.
    # Once active, only reserve + buffer is required; demanding another
    # full transfer's worth on every poll would double-count bytes written.
    try:
        paths = runtime_check(
            config, model, file, required_file_bytes=required, starting=starting,
        )
        if operation == "download":
            prepare_directories(config, model, file)
    except Exception as exc:
        raise SafetyShutdown(f"Worker preparation unsafe: {exc}") from exc

    CONTROL_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="worker-", dir=CONTROL_ROOT
    ) as temporary:
        request = Path(temporary) / "request.json"
        response = Path(temporary) / "response.json"
        request.write_text(json.dumps({
            "operation": operation,
            "parent_pid": os.getpid(),
            "config": config,
            "model": model,
            "file": file,
            "force_download": force_download,
        }), encoding="utf-8")

        def safety_check():
            return runtime_check(config, model, file)

        run_supervised(
            [sys.executable, "-m", "src.production_worker", str(request)],
            safety_check,
            env=worker_environment(paths),
        )
        try:
            if response.stat().st_size > 65536:
                raise ValueError("Oversized result")
            result = json.loads(response.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkerError("Worker result unavailable") from exc
        safety_check_after_result(config, model, file)
        return decode_result(operation, file, result)


def safety_check_after_result(config: dict, model: dict, file: dict) -> None:
    try:
        runtime_check(config, model, file)
    except Exception as exc:
        raise SafetyShutdown("Safety changed after worker completion") from exc
