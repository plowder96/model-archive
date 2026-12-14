import json

import pytest

from src.downloader import (
    validate_revision,
    validate_file_path,
    load_locked_models,
    select_model,
    select_files,
    validate_test_download,
    download_file,
)


VALID_REVISION = "a" * 40


def sample_model():

    return {
        "repo_id": "test/model",
        "revision": VALID_REVISION,
        "priority": 1,
        "enabled": True,
    }


def sample_files():

    return [
        {
            "path": "config.json",
            "size": 100,
        },
        {
            "path": "model.safetensors",
            "size": 1000,
        },
    ]


def test_valid_revision():

    validate_revision(VALID_REVISION)


def test_mutable_revision_rejected():

    with pytest.raises(ValueError):
        validate_revision("main")


def test_unsafe_file_path_rejected():

    with pytest.raises(ValueError):
        validate_file_path("../config.json")


def test_lock_rejects_duplicate_repository(tmp_path):

    path = tmp_path / "models.lock.json"

    path.write_text(json.dumps({
        "schema_version": 1,
        "models": [
            sample_model(),
            sample_model(),
        ],
    }))

    with pytest.raises(ValueError):
        load_locked_models(path)


def test_select_model():

    model = select_model(
        [sample_model()],
        "test/model",
    )

    assert model["repo_id"] == "test/model"


def test_missing_model_rejected():

    with pytest.raises(ValueError):

        select_model(
            [sample_model()],
            "test/missing",
        )


def test_select_all_files():

    manifest = {
        "files": sample_files(),
    }

    selected = select_files(manifest)

    assert len(selected) == 2


def test_select_specific_file():

    manifest = {
        "files": sample_files(),
    }

    selected = select_files(
        manifest,
        ["config.json"],
    )

    assert len(selected) == 1
    assert selected[0]["path"] == "config.json"


def test_missing_file_rejected():

    manifest = {
        "files": sample_files(),
    }

    with pytest.raises(ValueError):

        select_files(
            manifest,
            ["missing.json"],
        )


def test_large_test_download_rejected():

    files = [{
        "path": "model.safetensors",
        "size": 100_000_000,
    }]

    with pytest.raises(RuntimeError):
        validate_test_download(files)


def test_download_file_success(tmp_path, monkeypatch):

    content = b"sample configuration"

    file = {
        "path": "config.json",
        "size": len(content),
    }

    def fake_download(**kwargs):

        assert kwargs["revision"] == VALID_REVISION
        assert kwargs["filename"] == "config.json"

        path = (
            Path(kwargs["local_dir"])
            / kwargs["filename"]
        )

        path.write_bytes(content)

        return str(path)

    from pathlib import Path

    monkeypatch.setattr(
        "src.downloader.hf_hub_download",
        fake_download,
    )

    path = download_file(
        model=sample_model(),
        file=file,
        destination=tmp_path,
    )

    assert path.read_bytes() == content


def test_download_size_mismatch(tmp_path, monkeypatch):

    path = tmp_path / "config.json"
    path.write_bytes(b"incomplete")

    monkeypatch.setattr(
        "src.downloader.hf_hub_download",
        lambda **kwargs: str(path),
    )

    file = {
        "path": "config.json",
        "size": 100,
    }

    with pytest.raises(RuntimeError):

        download_file(
            model=sample_model(),
            file=file,
            destination=tmp_path,
        )
