"""G.4.5: persistent production acquisition orchestration."""

import logging
import re
import signal
import time
from contextlib import contextmanager

from src.production import ProductionPaths, validate_preflight
from src.production_runtime import (
    WorkerOperationError, run_file_worker, runtime_check,
)
from src.state import AcquisitionState
from src.supervisor import SafetyShutdown, WorkerError

logger = logging.getLogger("production-acquisition")
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 5


@contextmanager
def cooperative_shutdown():
    """Let the supervisor reap its process group on TERM or HUP."""
    previous = {}

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    try:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, interrupt)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def guard(config, model, file):
    try:
        return runtime_check(config, model, file)
    except Exception as exc:
        raise SafetyShutdown("Production safety check failed") from exc


def guarded_wait(config, model, file, seconds):
    deadline = time.monotonic() + seconds
    while True:
        guard(config, model, file)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(1, remaining))


def verify_and_record(state, config, model, file):
    state.set_status(model, file["path"], "verifying")
    result = run_file_worker(config, model, file, "verify", starting=False)
    guard(config, model, file)
    state.set_status(model, file["path"], "verified", sha256=result["sha256"])


def acquire_production_file(state, config, model, file):
    """Resume by verifying existing bytes. Safety interruptions stop the run."""
    name = file["path"]
    source_sha = file.get("sha256")
    source_blob = file.get("blob_id")
    valid_source = (
        isinstance(source_sha, str) and re.fullmatch(r"[0-9a-f]{64}", source_sha)
        if source_sha is not None else
        isinstance(source_blob, str) and re.fullmatch(r"[0-9a-f]{40}", source_blob)
    )
    if not valid_source:
        state.set_status(model, name, "failed", error="Invalid or missing source hash")
        return False

    try:
        paths = guard(config, model, file)
        force = False
        if (paths.repository / name).exists():
            try:
                verify_and_record(state, config, model, file)
                return True
            except WorkerOperationError as exc:
                if exc.kind != "integrity":
                    raise
                force = True

        for attempt in range(1, MAX_ATTEMPTS + 1):
            state.set_status(model, name, "downloading", increment_attempts=True)
            try:
                run_file_worker(
                    config, model, file, "download",
                    force_download=force, starting=False,
                )
                state.set_status(model, name, "downloaded")
                verify_and_record(state, config, model, file)
                return True
            except WorkerOperationError as exc:
                if exc.kind not in {"transient", "integrity"} or attempt == MAX_ATTEMPTS:
                    raise
                if exc.kind == "integrity":
                    force = True
                state.set_status(model, name, "retrying", error=exc.kind)
                guarded_wait(config, model, file, RETRY_BASE_SECONDS * 2 ** (attempt - 1))

    except (SafetyShutdown, KeyboardInterrupt):
        state.set_status(model, name, "paused", error="Safety or operator interruption")
        raise
    except WorkerError as exc:
        # Only store known classifications, never raw remote exception text.
        kind = exc.kind if isinstance(exc, WorkerOperationError) else "worker_failure"
        state.set_status(model, name, "failed", error=kind)
        logger.error("Production worker failed: %s | %s", name, kind)
        return False
    except OSError as exc:
        state.set_status(model, name, "paused", error="Local I/O interruption")
        raise SafetyShutdown("Local I/O interruption") from exc

    return False


def acquire_production_repository(state, config, model, manifest, files):
    """Register all expected files; stop on first failure or safety interruption."""
    state.register_files(model, manifest["files"])
    for index, file in enumerate(files, 1):
        logger.info("Production file %d/%d | %s", index, len(files), file["path"])
        if not acquire_production_file(state, config, model, file):
            return False
    return bool(files)


def execute_production(config, model, manifest, files):
    """Run after the acquisition CLI has acquired the exclusive process lock."""
    # Disabled, unsafe, or insufficient storage must not create the DB.
    validate_preflight(config, model, files)
    paths = ProductionPaths.from_model(config, model)
    with AcquisitionState(paths.database) as state:
        success = acquire_production_repository(state, config, model, manifest, files)
        return success, state.repository_summary(model)


def production_status(config, model):
    """Return the recorded snapshot, not an integrity recheck."""
    paths = ProductionPaths.from_model(config, model)
    if not paths.database.is_file():
        return None
    with AcquisitionState(paths.database) as state:
        return state.repository_summary(model)
