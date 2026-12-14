import hashlib

import pytest

from src.verification import (
    VerificationError,
    calculate_hashes,
    verify_file,
    verify_repository,
)


def create_sample_file(tmp_path):

    content = b"sample model configuration"

    path = tmp_path / "config.json"

    path.write_bytes(content)

    return path, content


def test_sha256_calculation(tmp_path):

    path, content = create_sample_file(tmp_path)

    result = calculate_hashes(path)

    assert result["sha256"] == (
        hashlib.sha256(content).hexdigest()
    )

    assert result["size"] == len(content)


def test_git_blob_calculation(tmp_path):

    path, content = create_sample_file(tmp_path)

    header = (
        f"blob {len(content)}\0"
    ).encode("utf-8")

    expected = hashlib.sha1(
        header + content
    ).hexdigest()

    result = calculate_hashes(
        path,
        include_git_blob=True,
    )

    assert result["git_blob_sha1"] == expected


def test_streaming_multiple_chunks(
    tmp_path,
    monkeypatch,
):

    path, content = create_sample_file(tmp_path)

    monkeypatch.setattr(
        "src.verification.CHUNK_SIZE",
        4,
    )

    result = calculate_hashes(path)

    assert result["sha256"] == (
        hashlib.sha256(content).hexdigest()
    )


def test_source_sha256_verified(tmp_path):

    path, content = create_sample_file(tmp_path)

    file = {
        "path": path.name,
        "size": len(content),
        "sha256": hashlib.sha256(
            content
        ).hexdigest(),
        "blob_id": None,
    }

    result = verify_file(file, tmp_path)

    assert result["status"] == "verified"
    assert result["source_verified"] is True
    assert result["verification_method"] == (
        "source_sha256"
    )


def test_git_blob_verified(tmp_path):

    path, content = create_sample_file(tmp_path)

    header = (
        f"blob {len(content)}\0"
    ).encode("utf-8")

    file = {
        "path": path.name,
        "size": len(content),
        "sha256": None,
        "blob_id": hashlib.sha1(
            header + content
        ).hexdigest(),
    }

    result = verify_file(file, tmp_path)

    assert result["status"] == "verified"
    assert result["verification_method"] == (
        "git_blob_sha1"
    )


def test_corrupted_file_rejected(tmp_path):

    path, content = create_sample_file(tmp_path)

    file = {
        "path": path.name,
        "size": len(content),
        "sha256": hashlib.sha256(
            content
        ).hexdigest(),
    }

    corrupted = (
        bytes([content[0] ^ 1])
        + content[1:]
    )

    path.write_bytes(corrupted)

    assert path.stat().st_size == len(content)

    with pytest.raises(VerificationError):
        verify_file(file, tmp_path)


def test_size_mismatch_rejected(tmp_path):

    path, content = create_sample_file(tmp_path)

    file = {
        "path": path.name,
        "size": len(content) + 1,
    }

    with pytest.raises(VerificationError):
        verify_file(file, tmp_path)


def test_missing_file_rejected(tmp_path):

    file = {
        "path": "missing.json",
        "size": 100,
    }

    with pytest.raises(VerificationError):
        verify_file(file, tmp_path)


def test_local_hash_without_source(tmp_path):

    path, content = create_sample_file(tmp_path)

    file = {
        "path": path.name,
        "size": len(content),
        "sha256": None,
        "blob_id": None,
    }

    result = verify_file(file, tmp_path)

    assert result["status"] == "local_hash_only"
    assert result["source_verified"] is False


def test_partial_repository_verification(tmp_path):

    path, content = create_sample_file(tmp_path)

    model = {
        "repo_id": "test/model",
        "revision": "a" * 40,
    }

    files = [{
        "path": path.name,
        "size": len(content),
        "sha256": hashlib.sha256(
            content
        ).hexdigest(),
    }]

    report = verify_repository(
        model=model,
        files=files,
        destination=tmp_path,
        expected_file_count=2,
    )

    assert report["selection_verified"] is True
    assert report["repository_verified"] is False


def test_complete_repository_verification(tmp_path):

    path, content = create_sample_file(tmp_path)

    model = {
        "repo_id": "test/model",
        "revision": "a" * 40,
    }

    files = [{
        "path": path.name,
        "size": len(content),
        "sha256": hashlib.sha256(
            content
        ).hexdigest(),
    }]

    report = verify_repository(
        model=model,
        files=files,
        destination=tmp_path,
        expected_file_count=1,
    )

    assert report["repository_verified"] is True
    assert report["files_verified"] == 1
    assert report["files_failed"] == 0
