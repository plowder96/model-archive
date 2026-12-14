import argparse
import hashlib
import json
import logging
import re

from datetime import datetime, timezone
from pathlib import Path

from src.downloader import (
    load_locked_models,
    select_model,
    load_manifest,
    select_files,
    repository_directory,
    validate_file_path,
)


# -------------------------------------------
# Configuration
# -------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VERIFICATION_DIR = (
    PROJECT_ROOT / "state" / "verification"
)

CHUNK_SIZE = 1024 * 1024


# -------------------------------------------
# Logging
# -------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger("verification")


# -------------------------------------------
# Verification exceptions
# -------------------------------------------

class VerificationError(Exception):
    pass


# -------------------------------------------
# Streaming file hashing
# -------------------------------------------

def calculate_hashes(
    path: Path,
    include_git_blob: bool = False,
) -> dict:

    sha256 = hashlib.sha256()

    git_sha1 = (
        hashlib.sha1()
        if include_git_blob
        else None
    )

    bytes_read = 0

    with path.open("rb") as file:

        initial_size = path.stat().st_size

        if git_sha1 is not None:

            header = (
                f"blob {initial_size}\0"
            ).encode("utf-8")

            git_sha1.update(header)

        while chunk := file.read(CHUNK_SIZE):

            sha256.update(chunk)

            if git_sha1 is not None:
                git_sha1.update(chunk)

            bytes_read += len(chunk)

    if bytes_read != initial_size:
        raise VerificationError(
            f"File size changed during hashing: {path}"
        )

    return {
        "size": bytes_read,
        "sha256": sha256.hexdigest(),
        "git_blob_sha1": (
            git_sha1.hexdigest()
            if git_sha1 is not None
            else None
        ),
    }


# -------------------------------------------
# Individual file verification
# -------------------------------------------

def verify_file(
    file: dict,
    destination: Path,
) -> dict:

    filename = file["path"]

    validate_file_path(filename)

    path = destination / filename

    if not path.resolve().is_relative_to(
        destination.resolve()
    ):
        raise VerificationError(
            f"File outside repository: {filename}"
        )

    if path.is_symlink() or not path.is_file():
        raise VerificationError(
            f"Missing or invalid file: {filename}"
        )

    expected_size = file["size"]
    actual_size = path.stat().st_size

    if actual_size != expected_size:
        raise VerificationError(
            f"Size mismatch for {filename}: "
            f"expected {expected_size}, "
            f"received {actual_size}"
        )

    source_sha256 = file.get("sha256")
    source_blob = file.get("blob_id")

    # LFS file: use the published SHA-256.
    if source_sha256 is not None:

        if not re.fullmatch(
            r"[0-9a-f]{64}", source_sha256
        ):
            raise VerificationError(
                f"Invalid source SHA-256: {filename}"
            )

        hashes = calculate_hashes(path)

        if hashes["sha256"] != source_sha256:
            raise VerificationError(
                f"SHA-256 mismatch: {filename}"
            )

        method = "source_sha256"
        source_verified = True

    # Ordinary Git file: calculate its blob hash.
    elif source_blob is not None:

        if not re.fullmatch(
            r"[0-9a-f]{40}", source_blob
        ):
            raise VerificationError(
                f"Invalid Git blob ID: {filename}"
            )

        hashes = calculate_hashes(
            path,
            include_git_blob=True,
        )

        if hashes["git_blob_sha1"] != source_blob:
            raise VerificationError(
                f"Git blob hash mismatch: {filename}"
            )

        method = "git_blob_sha1"
        source_verified = True

    # No published source identifier.
    else:

        hashes = calculate_hashes(path)

        method = "local_sha256_only"
        source_verified = False

    if hashes["size"] != expected_size:
        raise VerificationError(
            f"Size changed during verification: {filename}"
        )

    return {
        "path": filename,
        "size": hashes["size"],
        "sha256": hashes["sha256"],
        "git_blob_sha1": hashes["git_blob_sha1"],
        "source_sha256": source_sha256,
        "source_blob_id": source_blob,
        "verification_method": method,
        "source_verified": source_verified,
        "status": (
            "verified"
            if source_verified
            else "local_hash_only"
        ),
        "verified_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }


# -------------------------------------------
# Repository verification
# -------------------------------------------

def verify_repository(
    model: dict,
    files: list[dict],
    destination: Path,
    expected_file_count: int,
) -> dict:

    results = []

    for index, file in enumerate(files, start=1):

        filename = file["path"]

        logger.info(
            "Verifying file %s/%s | %s",
            index,
            len(files),
            filename,
        )

        try:

            result = verify_file(
                file,
                destination,
            )

            logger.info(
                "%s | %s",
                result["status"],
                filename,
            )

        except (VerificationError, OSError) as exc:

            logger.error("%s", exc)

            result = {
                "path": filename,
                "status": "failed",
                "source_verified": False,
                "error": str(exc),
            }

        results.append(result)

    verified = sum(
        result["status"] == "verified"
        for result in results
    )

    local_only = sum(
        result["status"] == "local_hash_only"
        for result in results
    )

    failed = sum(
        result["status"] == "failed"
        for result in results
    )

    selection_verified = (
        bool(files)
        and verified == len(files)
    )

    complete_selection = (
        len(files) == expected_file_count
    )

    return {
        "schema_version": 1,
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "verified_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "expected_repository_files": (
            expected_file_count
        ),
        "files_selected": len(files),
        "files_verified": verified,
        "files_local_hash_only": local_only,
        "files_failed": failed,
        "selection_verified": selection_verified,
        "repository_verified": (
            complete_selection
            and selection_verified
        ),
        "files": results,
    }


# -------------------------------------------
# Verification report persistence
# -------------------------------------------

def save_verification_report(
    report: dict,
) -> Path:

    destination = (
        VERIFICATION_DIR
        / report["repo_id"]
        / report["revision"]
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    scope = (
        "full"
        if report["files_selected"]
        == report["expected_repository_files"]
        else "partial"
    )

    filename = f"verification.{scope}.json"

    path = destination / filename
    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)

    return path


# -------------------------------------------
# Report summary
# -------------------------------------------

def print_report(report: dict) -> None:

    print("\nVerification summary")
    print("-" * 40)

    print("Repository:", report["repo_id"])
    print("Revision:", report["revision"])

    print(
        "Files selected:",
        report["files_selected"],
    )

    print(
        "Source verified:",
        report["files_verified"],
    )

    print(
        "Local hash only:",
        report["files_local_hash_only"],
    )

    print(
        "Failed:",
        report["files_failed"],
    )

    print(
        "Selected files verified:",
        report["selection_verified"],
    )

    print(
        "Complete repository verified:",
        report["repository_verified"],
    )


# -------------------------------------------
# Command-line interface
# -------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Verify downloaded model files"
    )

    parser.add_argument("repo_id")

    parser.add_argument(
        "--file",
        action="append",
        dest="filenames",
        help="Select a file; may be repeated",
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

    destination = repository_directory(model)

    report = verify_repository(
        model=model,
        files=files,
        destination=destination,
        expected_file_count=manifest["file_count"],
    )

    report_path = save_verification_report(
        report
    )

    print_report(report)

    print(
        f"\nReport saved to: {report_path}"
    )

    if not report["selection_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
