import argparse
import fcntl
import json
import logging
import time

from contextlib import contextmanager
from pathlib import Path

import httpx

from src.downloader import (
    load_locked_models,
    select_model,
    load_manifest,
    select_files,
    repository_directory,
    validate_file_path,
    validate_test_download,
    print_download_plan,
    download_file,
)

from src.verification import (
    VerificationError,
    verify_file,
)

from src.state import AcquisitionState


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCK_FILE = (
    PROJECT_ROOT / "state" / "acquisition.lock"
)

MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 5


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger("acquisition")


# -------------------------------------------
# Exclusive acquisition process lock
# -------------------------------------------

@contextmanager
def exclusive_lock(path: Path = LOCK_FILE):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("a+") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )

        except BlockingIOError as exc:

            raise RuntimeError(
                "Another acquisition process is running"
            ) from exc

        try:
            yield

        finally:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_UN,
            )


# -------------------------------------------
# Retry policy
# -------------------------------------------

def is_retryable(exc: Exception) -> bool:

    if isinstance(exc, VerificationError):
        return True

    response = getattr(exc, "response", None)

    if response is not None:

        status = response.status_code

        return (
            status in {408, 429}
            or 500 <= status < 600
        )

    return isinstance(
        exc,
        (
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    )


def retry_delay(attempt: int) -> int:

    return RETRY_BASE_SECONDS * (
        2 ** (attempt - 1)
    )


# -------------------------------------------
# Source verification
# -------------------------------------------

def verify_and_record(
    state: AcquisitionState,
    model: dict,
    file: dict,
    destination: Path,
) -> dict:

    filename = file["path"]

    state.set_status(
        model,
        filename,
        "verifying",
    )

    result = verify_file(
        file,
        destination,
    )

    if not result["source_verified"]:

        raise VerificationError(
            "Source verification unavailable"
        )

    state.set_status(
        model,
        filename,
        "verified",
        sha256=result["sha256"],
    )

    logger.info(
        "Verified: %s",
        filename,
    )

    return result


# -------------------------------------------
# Individual file acquisition
# -------------------------------------------

def acquire_file(
    state: AcquisitionState,
    model: dict,
    file: dict,
    destination: Path,
) -> bool:

    filename = file["path"]

    validate_file_path(filename)

    local_path = destination / filename

    if not local_path.resolve().is_relative_to(
        destination.resolve()
    ):

        raise RuntimeError(
            f"Unsafe local path: {filename}"
        )

    if local_path.is_symlink():

        raise RuntimeError(
            f"Unexpected symbolic link: {filename}"
        )

    if not (
        file.get("sha256")
        or file.get("blob_id")
    ):

        state.set_status(
            model,
            filename,
            "failed",
            error="Source hash unavailable",
        )

        return False

    force_download = False

    # Attempt to reuse an existing local file.
    # Verify it regardless of its database state.

    if local_path.exists():

        logger.info(
            "Checking existing file: %s",
            filename,
        )

        try:

            verify_and_record(
                state,
                model,
                file,
                destination,
            )

            logger.info(
                "Reusing verified file: %s",
                filename,
            )

            return True

        except VerificationError:

            if not local_path.is_file():
                raise

            logger.warning(
                "Existing file failed verification: %s",
                filename,
            )

            force_download = True

    # Download and verify with bounded retries.

    for attempt in range(1, MAX_ATTEMPTS + 1):

        state.set_status(
            model,
            filename,
            "downloading",
            increment_attempts=True,
        )

        logger.info(
            "Attempt %s/%s | %s",
            attempt,
            MAX_ATTEMPTS,
            filename,
        )

        try:

            # Retain the Phase D development safeguards.
            validate_test_download([file])

            download_file(
                model=model,
                file=file,
                destination=destination,
                force_download=force_download,
            )

            state.set_status(
                model,
                filename,
                "downloaded",
            )

            verify_and_record(
                state,
                model,
                file,
                destination,
            )

            return True

        except Exception as exc:

            # Avoid persisting URLs, credentials or
            # sensitive HTTP response contents.
            error = type(exc).__name__

            response = getattr(
                exc,
                "response",
                None,
            )

            if response is not None:
                error += f" HTTP {response.status_code}"

            logger.error(
                "Acquisition error | %s | %s",
                filename,
                error,
            )

            # A hash mismatch requires fresh contents.
            if isinstance(exc, VerificationError):
                force_download = True

            # A completed but incorrectly sized file
            # can also require a fresh transfer.
            if (
                isinstance(exc, RuntimeError)
                and str(exc).startswith("Size mismatch")
            ):
                force_download = True
                retryable = True
            else:
                retryable = is_retryable(exc)

            if (
                attempt == MAX_ATTEMPTS
                or not retryable
            ):

                state.set_status(
                    model,
                    filename,
                    "failed",
                    error=error,
                )

                return False

            state.set_status(
                model,
                filename,
                "retrying",
                error=error,
            )

            delay = retry_delay(attempt)

            logger.warning(
                "Retrying in %s seconds",
                delay,
            )

            time.sleep(delay)

    return False


# -------------------------------------------
# Repository acquisition
# -------------------------------------------

def acquire_repository(
    state: AcquisitionState,
    model: dict,
    manifest: dict,
    files: list[dict],
    destination: Path,
) -> bool:

    validate_test_download(files)

    # Register ALL expected files, not only the
    # selected subset.

    state.register_files(
        model,
        manifest["files"],
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful = 0

    for index, file in enumerate(files, start=1):

        logger.info(
            "Processing file %s/%s",
            index,
            len(files),
        )

        if acquire_file(
            state,
            model,
            file,
            destination,
        ):

            successful += 1

    logger.info(
        "Selected files acquired and verified: %s/%s",
        successful,
        len(files),
    )

    return (
        bool(files)
        and successful == len(files)
    )


# -------------------------------------------
# Progress reporting
# -------------------------------------------

def print_status(summary: dict) -> None:

    total = summary["total_bytes"]
    verified = summary["verified_bytes"]

    percentage = (
        verified / total * 100
        if total
        else 0
    )

    print("\nAcquisition status")
    print("-" * 40)

    print("Repository:", summary["repo_id"])
    print("Revision:", summary["revision"])

    print(
        f"Verified files: "
        f"{summary['verified_files']}/"
        f"{summary['total_files']}"
    )

    print(
        f"Verified bytes: "
        f"{verified:,}/{total:,}"
    )

    print(f"Byte progress: {percentage:.2f}%")

    print("\nFile states:")

    for status, count in summary["statuses"].items():

        print(f"  {status}: {count}")

    print(
        "\nRepository verified:",
        summary["repository_verified"],
    )


# -------------------------------------------
# Command-line interface
# -------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Stateful model acquisition"
    )

    parser.add_argument("repo_id")

    parser.add_argument(
        "--production",
        action="store_true",
        help="Select production paths, state and safety guards",
    )

    parser.add_argument(
        "--file",
        action="append",
        dest="filenames",
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--execute",
        action="store_true",
    )

    mode.add_argument(
        "--status",
        action="store_true",
    )

    args = parser.parse_args()

    models = load_locked_models()

    model = select_model(
        models,
        args.repo_id,
    )

    manifest = load_manifest(model)

    files = select_files(
        manifest,
        args.filenames,
    )

    if args.production:
        from src.production import inspect_preflight
        from src.production_acquisition import (
            cooperative_shutdown, execute_production, production_status,
        )
        from src.supervisor import SafetyShutdown
        from src.storage import load_storage_config, StorageSafetyError
        from src.thermal import ThermalSafetyError

        try:
            config = load_storage_config()
            if args.status:
                with exclusive_lock():
                    summary = production_status(config, model)
                if summary is None:
                    print("No production acquisition database present")
                else:
                    print("Recorded production state (not a fresh integrity check)")
                    print_status(summary)
                return
            if args.execute:
                with cooperative_shutdown(), exclusive_lock():
                    success, summary = execute_production(config, model, manifest, files)
                print_status(summary)
                if not success:
                    raise SystemExit(1)
                return
            report = inspect_preflight(config, model, files)
        except SafetyShutdown as exc:
            logger.error("PRODUCTION SAFETY SHUTDOWN: %s", exc)
            raise SystemExit(75) from exc
        except (StorageSafetyError, ThermalSafetyError, OSError,
                ValueError, KeyError, TypeError, RuntimeError) as exc:
            logger.error("PRODUCTION PREFLIGHT/EXECUTION ERROR: %s", exc)
            raise SystemExit(1) from exc

        print_download_plan(
            model, files, Path(report["paths"]["repository"])
        )
        print(json.dumps(report, indent=2))
        if not report["batch_estimate_fits"]:
            logger.error("Selected batch exceeds estimated available space")
            raise SystemExit(1)
        print("\nProduction inspection passed; no acquisition performed")
        return

    destination = repository_directory(model)

    if not args.execute and not args.status:

        print_download_plan(
            model,
            files,
            destination,
        )

        print("\nDry run: no acquisition performed")
        return

    with exclusive_lock():

        with AcquisitionState() as state:

            if args.status:

                summary = state.repository_summary(
                    model
                )

                print_status(summary)
                return

            successful = acquire_repository(
                state=state,
                model=model,
                manifest=manifest,
                files=files,
                destination=destination,
            )

            summary = state.repository_summary(
                model
            )

            print_status(summary)

            if not successful:
                raise SystemExit(1)


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        logger.warning(
            "Acquisition interrupted; "
            "progress remains recorded"
        )

        raise SystemExit(130)
