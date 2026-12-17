"""Internal production worker entry point, invoked by production_runtime.

Download and verification run in a child process so the supervisor can
interrupt either operation. This is not a public acquisition CLI.
"""

import argparse
import ctypes
import logging
import signal
import json
import os
from pathlib import Path

from src.production_runtime import (
    CONTROL_ROOT,
    OPERATIONS,
    runtime_check,
    ERROR_KINDS,
    worker_environment,
)


def execute_request(request: dict) -> dict:
    operation = request["operation"]
    if operation not in OPERATIONS:
        raise ValueError("Unknown worker operation")
    config = request["config"]
    model = request["model"]
    file = request["file"]
    force = request["force_download"]
    if type(force) is not bool or (force and operation != "download"):
        raise ValueError("Invalid force flag")
    if type(file["size"]) is not int or file["size"] < 0:
        raise ValueError("Invalid file size")

    # Check the execution gate and all destinations again in the child.
    from src.supervisor import SafetyShutdown

    try:
        paths = runtime_check(
            config, model, file,
            required_file_bytes=file["size"] if operation == "download" else 0,
        )
    except Exception as exc:
        raise SafetyShutdown("Child safety check failed") from exc
    expected_env = worker_environment(paths)
    for name in (
        "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE",
        "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
        "TMPDIR", "TEMP", "TMP", "HF_XET_HIGH_PERFORMANCE",
        "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES",
    ):
        if os.environ.get(name) != expected_env[name]:
            raise RuntimeError(f"Unexpected worker environment: {name}")

    # Import HF-dependent modules only after the environment check.
    from src.downloader import (
        download_file, load_locked_models, select_model, load_manifest,
    )
    from src.verification import verify_file

    locked_model = select_model(load_locked_models(), model["repo_id"])
    if locked_model != model:
        raise RuntimeError("Locked model changed")
    manifest = load_manifest(locked_model)
    if file not in manifest["files"]:
        raise RuntimeError("Locked manifest file changed")

    if operation == "download":
        path = download_file(
            model=model, file=file, destination=paths.repository,
            force_download=force,
        )
        return {
            "operation": operation,
            "path": file["path"],
            "size": path.stat().st_size,
        }

    result = verify_file(file, paths.repository)
    return {"operation": operation, **result}


def arm_parent_death(parent_pid: int) -> None:
    """Linux: kill the direct worker if its supervising parent disappears."""
    if type(parent_pid) is not int or parent_pid <= 1:
        raise RuntimeError("Invalid supervising parent")
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_PDEATHSIG = 1. Set first, then check for the startup race.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Unable to arm parent-death protection")
    if os.getppid() != parent_pid:
        raise RuntimeError("Supervising parent is no longer present")


def classify_failure(exc: Exception) -> str:
    """Do not send exception messages, URLs, or credentials to the parent."""
    from src.storage import StorageSafetyError
    from src.thermal import ThermalSafetyError
    from src.supervisor import SafetyShutdown

    if isinstance(exc, (StorageSafetyError, ThermalSafetyError, SafetyShutdown)):
        return "safety"

    # Imports are deferred until execution; tests can mock dependencies.
    from src.verification import VerificationError
    import httpx

    if isinstance(exc, VerificationError) or (
        isinstance(exc, RuntimeError) and str(exc).startswith("Size mismatch")
    ):
        return "integrity"
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return "transient" if status in {408, 429} or 500 <= status < 600 else "permanent"
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)):
        return "transient"
    if isinstance(exc, OSError):
        return "safety"
    return "permanent"


def main():
    parser = argparse.ArgumentParser(description="Internal supervised production worker")
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    path = args.request
    if (
        path.name != "request.json"
        or not path.parent.name.startswith("worker-")
        or path.parent.parent.resolve() != CONTROL_ROOT.resolve()
        or path.parent.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 65536
    ):
        parser.error("Invalid internal request path")
    request = json.loads(path.read_text(encoding="utf-8"))
    arm_parent_death(request["parent_pid"])
    try:
        result = execute_request(request)
    except Exception as exc:
        kind = classify_failure(exc)
        assert kind in ERROR_KINDS
        logging.error("Production worker failed: %s (%s)", kind, type(exc).__name__)
        result = {
            "operation": request["operation"],
            "path": request["file"]["path"],
            "error_kind": kind,
        }
    response = path.parent / "response.json"
    with response.open("x", encoding="utf-8") as output:
        json.dump(result, output)


if __name__ == "__main__":
    main()
