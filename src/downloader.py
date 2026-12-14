import argparse
import json
import logging
import re
import shutil

from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download


# -------------------------------------------
# Configuration
# -------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCK_PATH = PROJECT_ROOT / "config" / "models.lock.json"
MANIFEST_DIR = PROJECT_ROOT / "state" / "manifests"
TEST_ROOT = PROJECT_ROOT / "state" / "download_test"

MAX_TEST_FILE_BYTES = 10_000_000
MAX_TEST_DOWNLOAD_BYTES = 50_000_000
MIN_TEST_FREE_BYTES = 2_000_000_000


# -------------------------------------------
# Logging
# -------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger("downloader")


# -------------------------------------------
# Input validation
# -------------------------------------------

def validate_revision(revision: str) -> None:

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            f"Expected immutable commit hash: {revision}"
        )


def validate_file_path(filename: str) -> None:

    path = PurePosixPath(filename)

    if (
        not filename
        or path.is_absolute()
        or ".." in filename.split("/")
        or "." in filename.split("/")
        or "" in filename.split("/")
        or "\\" in filename
        or "\x00" in filename
        or path.parts[0] == ".cache"
    ):
        raise ValueError(
            f"Unsafe repository file path: {filename}"
        )


# -------------------------------------------
# Locked inventory
# -------------------------------------------

def load_locked_models(
    path: Path = LOCK_PATH,
) -> list[dict]:

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported lock schema")

    models = []
    seen = set()

    for model in data["models"]:

        repo_id = model["repo_id"]

        if not re.fullmatch(
            r"[\w.-]+/[\w.-]+", repo_id
        ) or any(
            part in {".", ".."}
            for part in repo_id.split("/")
        ):
            raise ValueError(
                f"Invalid repository ID: {repo_id}"
            )

        validate_revision(model["revision"])

        if repo_id in seen:
            raise ValueError(
                f"Duplicate repository: {repo_id}"
            )

        seen.add(repo_id)

        if model.get("enabled", True):
            models.append(model)

    return sorted(
        models,
        key=lambda model: model["priority"],
    )


def select_model(
    models: list[dict],
    repo_id: str,
) -> dict:

    for model in models:

        if model["repo_id"] == repo_id:
            return model

    raise ValueError(
        f"Repository not found in enabled lock inventory: "
        f"{repo_id}"
    )


# -------------------------------------------
# Manifest loading
# -------------------------------------------

def load_manifest(model: dict) -> dict:

    path = (
        MANIFEST_DIR
        / model["repo_id"]
        / model["revision"]
        / "manifest.json"
    )

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")

    if manifest["repo_id"] != model["repo_id"]:
        raise ValueError("Manifest repository mismatch")

    if manifest["revision"] != model["revision"]:
        raise ValueError("Manifest revision mismatch")

    files = manifest["files"]
    seen = set()

    for file in files:

        filename = file["path"]
        validate_file_path(filename)

        if filename in seen:
            raise ValueError(
                f"Duplicate manifest file: {filename}"
            )

        seen.add(filename)

        size = file["size"]

        if type(size) is not int or size < 0:
            raise ValueError(
                f"Invalid or unknown file size: {filename}"
            )

    if not files:
        raise ValueError("Empty repository manifest")

    if len(files) != manifest["file_count"]:
        raise ValueError("Manifest file count mismatch")

    if sum(f["size"] for f in files) != manifest["total_bytes"]:
        raise ValueError("Manifest total size mismatch")

    return manifest


# -------------------------------------------
# File selection
# -------------------------------------------

def select_files(
    manifest: dict,
    filenames: list[str] | None = None,
) -> list[dict]:

    files = manifest["files"]

    if not filenames:
        return files

    requested = set(filenames)

    selected = [
        file
        for file in files
        if file["path"] in requested
    ]

    found = {
        file["path"]
        for file in selected
    }

    missing = requested - found

    if missing:
        raise ValueError(
            f"Files not found in manifest: {sorted(missing)}"
        )

    return selected


# -------------------------------------------
# Download planning
# -------------------------------------------

def repository_directory(model: dict) -> Path:

    return (
        TEST_ROOT
        / "models"
        / model["repo_id"]
        / model["revision"]
    )


def print_download_plan(
    model: dict,
    files: list[dict],
    destination: Path,
) -> None:

    total_bytes = sum(
        file["size"]
        for file in files
    )

    print(f"\nRepository: {model['repo_id']}")
    print(f"Revision: {model['revision']}")
    print(f"Destination: {destination}")
    print(f"Files selected: {len(files)}")
    print(f"Total bytes: {total_bytes:,}")
    print(f"Total GB: {total_bytes / 1e9:.4f}")

    print("\nSelected files:")

    for file in files:
        print(
            f"  {file['path']} "
            f"({file['size']:,} bytes)"
        )


# -------------------------------------------
# Temporary development safeguards
# -------------------------------------------

def validate_test_download(files: list[dict]) -> None:

    total_bytes = sum(
        file["size"]
        for file in files
    )

    for file in files:

        if file["size"] > MAX_TEST_FILE_BYTES:
            raise RuntimeError(
                f"File exceeds development download limit: "
                f"{file['path']}"
            )

    if total_bytes > MAX_TEST_DOWNLOAD_BYTES:
        raise RuntimeError(
            "Selected files exceed development batch limit"
        )

    TEST_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    free_bytes = shutil.disk_usage(TEST_ROOT).free

    if free_bytes < MIN_TEST_FREE_BYTES + total_bytes:
        raise RuntimeError(
            "Insufficient space for test download"
        )


# -------------------------------------------
# Individual file acquisition
# -------------------------------------------

def download_file(
    model: dict,
    file: dict,
    destination: Path,
    *,
    force_download: bool = False,
) -> Path:

    filename = file["path"]

    validate_file_path(filename)
    validate_revision(model["revision"])

    logger.info(
        "Downloading %s | %s | force=%s",
        model["repo_id"],
        filename,
        force_download,
    )

    result = hf_hub_download(
        repo_id=model["repo_id"],
        filename=filename,
        revision=model["revision"],
        repo_type="model",
        local_dir=destination,
        force_download=force_download,
    )

    downloaded_path = Path(result)
    expected_path = destination / filename

    if downloaded_path.resolve() != expected_path.resolve():
        raise RuntimeError(
            f"Unexpected download destination: "
            f"{downloaded_path}"
        )

    if not downloaded_path.resolve().is_relative_to(
        destination.resolve()
    ):
        raise RuntimeError(
            "Download resolved outside repository"
        )

    if (
        downloaded_path.is_symlink()
        or not downloaded_path.is_file()
    ):
        raise RuntimeError(
            f"Downloaded file missing or invalid: "
            f"{filename}"
        )

    actual_size = downloaded_path.stat().st_size

    if actual_size != file["size"]:
        raise RuntimeError(
            f"Size mismatch for {filename}: "
            f"expected {file['size']}, "
            f"received {actual_size}"
        )

    logger.info(
        "Size validated: %s (%s bytes)",
        filename,
        actual_size,
    )

    return downloaded_path


# -------------------------------------------
# Repository acquisition
# -------------------------------------------

def download_repository(
    model: dict,
    files: list[dict],
    destination: Path,
) -> None:

    validate_test_download(files)

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(files)

    for index, file in enumerate(files, start=1):

        logger.info(
            "File %s/%s",
            index,
            total,
        )

        download_file(
            model=model,
            file=file,
            destination=destination,
        )

    logger.info(
        "Download completed: %s",
        model["repo_id"],
    )

    logger.info(
        "Files size-validated: %s/%s",
        total,
        total,
    )

    logger.info(
        "Cryptographic integrity verification pending"
    )


# -------------------------------------------
# Command-line interface
# -------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Download locked model repository files"
    )

    parser.add_argument("repo_id")

    parser.add_argument(
        "--file",
        action="append",
        dest="filenames",
        help="Select a repository file; may be repeated",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform actual development download",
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

    print_download_plan(
        model,
        files,
        destination,
    )

    if not args.execute:
        print("\nDry run: no files downloaded")
        return

    download_repository(
        model,
        files,
        destination,
    )


if __name__ == "__main__":
    main()
