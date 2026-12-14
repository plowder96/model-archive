import hashlib

import pytest

from src import acquisition

from src.state import AcquisitionState


MODEL = {
    "repo_id": "test/model",
    "revision": "a" * 40,
}

CONTENT = b"sample model configuration"

FILE = {
    "path": "config.json",
    "size": len(CONTENT),
    "sha256": hashlib.sha256(CONTENT).hexdigest(),
    "blob_id": None,
}


@pytest.fixture
def environment(tmp_path, monkeypatch):

    destination = tmp_path / "model"
    destination.mkdir()

    database = tmp_path / "state.sqlite3"

    monkeypatch.setattr(
        acquisition,
        "validate_test_download",
        lambda files: None,
    )

    monkeypatch.setattr(
        acquisition.time,
        "sleep",
        lambda seconds: None,
    )

    with AcquisitionState(database) as state:

        state.register_files(MODEL, [FILE])

        yield state, destination


def test_existing_valid_file_reused(
    environment,
    monkeypatch,
):

    state, destination = environment

    path = destination / FILE["path"]
    path.write_bytes(CONTENT)

    def unexpected_download(**kwargs):

        pytest.fail(
            "Existing valid file was downloaded again"
        )

    monkeypatch.setattr(
        acquisition,
        "download_file",
        unexpected_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is True
    assert row["status"] == "verified"
    assert row["attempts"] == 0


def test_corrupted_file_forces_download(
    environment,
    monkeypatch,
):

    state, destination = environment

    path = destination / FILE["path"]

    corrupted = (
        bytes([CONTENT[0] ^ 1])
        + CONTENT[1:]
    )

    path.write_bytes(corrupted)

    def fake_download(**kwargs):

        assert kwargs["force_download"] is True

        path.write_bytes(CONTENT)

        return path

    monkeypatch.setattr(
        acquisition,
        "download_file",
        fake_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is True
    assert row["status"] == "verified"
    assert row["attempts"] == 1
    assert path.read_bytes() == CONTENT


def test_temporary_failure_retried(
    environment,
    monkeypatch,
):

    state, destination = environment

    attempts = []

    def fake_download(**kwargs):

        attempts.append(1)

        if len(attempts) == 1:

            raise ConnectionError(
                "Simulated connection failure"
            )

        path = destination / FILE["path"]
        path.write_bytes(CONTENT)

        return path

    monkeypatch.setattr(
        acquisition,
        "download_file",
        fake_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is True
    assert len(attempts) == 2
    assert row["attempts"] == 2
    assert row["status"] == "verified"


def test_retry_limit_enforced(
    environment,
    monkeypatch,
):

    state, destination = environment

    def failed_download(**kwargs):

        raise ConnectionError(
            "Simulated persistent failure"
        )

    monkeypatch.setattr(
        acquisition,
        "download_file",
        failed_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is False
    assert row["status"] == "failed"

    assert row["attempts"] == (
        acquisition.MAX_ATTEMPTS
    )


def test_permanent_error_not_retried(
    environment,
    monkeypatch,
):

    state, destination = environment

    def failed_download(**kwargs):

        raise PermissionError(
            "Simulated local permission failure"
        )

    monkeypatch.setattr(
        acquisition,
        "download_file",
        failed_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is False
    assert row["status"] == "failed"
    assert row["attempts"] == 1


def test_interrupted_acquisition_can_resume(
    environment,
    monkeypatch,
):

    state, destination = environment

    def interrupted_download(**kwargs):

        raise KeyboardInterrupt

    monkeypatch.setattr(
        acquisition,
        "download_file",
        interrupted_download,
    )

    with pytest.raises(KeyboardInterrupt):

        acquisition.acquire_file(
            state,
            MODEL,
            FILE,
            destination,
        )

    row = state.get_file(MODEL, FILE["path"])

    assert row["status"] == "downloading"
    assert row["attempts"] == 1

    def recovered_download(**kwargs):

        path = destination / FILE["path"]
        path.write_bytes(CONTENT)

        return path

    monkeypatch.setattr(
        acquisition,
        "download_file",
        recovered_download,
    )

    result = acquisition.acquire_file(
        state,
        MODEL,
        FILE,
        destination,
    )

    row = state.get_file(MODEL, FILE["path"])

    assert result is True
    assert row["status"] == "verified"
    assert row["attempts"] == 2


def test_exclusive_process_lock(tmp_path):

    lock_path = tmp_path / "acquisition.lock"

    with acquisition.exclusive_lock(lock_path):

        with pytest.raises(RuntimeError):

            with acquisition.exclusive_lock(lock_path):
                pass

    # The lock can be acquired again after release.

    with acquisition.exclusive_lock(lock_path):
        pass
