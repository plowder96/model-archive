
from src.domain import RepositoryFile, RepositoryManifest


def sample_manifest():

    return RepositoryManifest(
        repo_id="test/model",
        revision="test-revision",
        source_url="https://huggingface.co/test/model",
        inspected_at="2026-12-13T00:00:00+00:00",
        private=False,
        gated=False,
        license=None,
        files=(
            RepositoryFile(
                path="config.json",
                size=100,
                blob_id=None,
                sha256=None,
            ),
            RepositoryFile(
                path="model.safetensors",
                size=1000,
                blob_id=None,
                sha256=None,
            ),
            RepositoryFile(
                path="README.md",
                size=None,
                blob_id=None,
                sha256=None,
            ),
        ),
    )


def test_total_bytes():
    manifest = sample_manifest()

    assert manifest.total_bytes == 1100


def test_file_count():
    manifest = sample_manifest()

    assert manifest.file_count == 3


def test_unknown_sizes():
    manifest = sample_manifest()

    assert manifest.unknown_sizes == 1

