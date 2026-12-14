import argparse
import json

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

from src.domain import RepositoryFile, RepositoryManifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_ROOT / "state" / "manifests"


def inspect_repository(
    repo_id: str,
    revision: str = "main",
) -> RepositoryManifest:

    api = HfApi()

    info = api.model_info(
        repo_id=repo_id,
        revision=revision,
        files_metadata=True,
    )

    if not info.sha:
        raise ValueError("Repository revision unavailable")

    if not info.siblings:
        raise ValueError("Repository file inventory unavailable")

    files = []

    for file in info.siblings:

        source_sha256 = None

        if file.lfs is not None:
            source_sha256 = file.lfs.sha256

        repository_file = RepositoryFile(
            path=file.rfilename,
            size=file.size,
            blob_id=file.blob_id,
            sha256=source_sha256,
        )

        files.append(repository_file)

    license_id = None

    if info.card_data is not None:
        license_id = info.card_data.get("license")

    return RepositoryManifest(
        repo_id=info.id,
        revision=info.sha,
        source_url=f"https://huggingface.co/{info.id}",
        inspected_at=datetime.now(
            timezone.utc
        ).isoformat(),
        private=info.private,
        gated=info.gated,
        license=license_id,
        files=tuple(files),
    )


def save_manifest(
    manifest: RepositoryManifest,
) -> Path:

    destination = (
        MANIFEST_DIR
        / manifest.repo_id
        / manifest.revision
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = destination / "manifest.json"

    data = asdict(manifest)

    data["schema_version"] = 1
    data["total_bytes"] = manifest.total_bytes
    data["file_count"] = manifest.file_count
    data["unknown_sizes"] = manifest.unknown_sizes

    temporary_path = manifest_path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(manifest_path)

    return manifest_path


def print_summary(
    manifest: RepositoryManifest,
) -> None:

    hashed_files = sum(
        1 for file in manifest.files
        if file.sha256 is not None
    )

    print(f"Repository: {manifest.repo_id}")
    print(f"Revision: {manifest.revision}")
    print(f"Private: {manifest.private}")
    print(f"Gated: {manifest.gated}")
    print(f"License: {manifest.license}")

    print("\nRepository summary:")
    print(f"Files: {manifest.file_count}")
    print(f"Total known bytes: {manifest.total_bytes:,}")
    print(f"Total known GB: {manifest.total_bytes / 1e9:.2f}")
    print(f"Total known TB: {manifest.total_bytes / 1e12:.4f}")
    print(f"Files with unknown sizes: {manifest.unknown_sizes}")
    print(f"Files with source SHA-256: {hashed_files}")


def main():

    parser = argparse.ArgumentParser(
        description="Inspect a Hugging Face model repository"
    )

    parser.add_argument("repo_id")

    parser.add_argument(
        "--revision",
        default="main",
    )

    args = parser.parse_args()

    manifest = inspect_repository(
        repo_id=args.repo_id,
        revision=args.revision,
    )

    manifest_path = save_manifest(manifest)

    print_summary(manifest)

    print(f"\nManifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()

