import pytest

from src.state import AcquisitionState


MODEL = {
    "repo_id": "test/model",
    "revision": "a" * 40,
}

FILES = [
    {"path": "config.json", "size": 100},
    {"path": "weights.bin", "size": 900},
]


def test_state_persists_after_reopen(tmp_path):

    database = tmp_path / "state.sqlite3"

    with AcquisitionState(database) as state:

        state.register_files(MODEL, FILES)

        state.set_status(
            MODEL,
            "config.json",
            "verified",
            sha256="b" * 64,
        )

    with AcquisitionState(database) as state:

        row = state.get_file(
            MODEL,
            "config.json",
        )

        assert row["status"] == "verified"
        assert row["sha256"] == "b" * 64


def test_registration_preserves_existing_state(
    tmp_path,
):

    with AcquisitionState(
        tmp_path / "state.sqlite3"
    ) as state:

        state.register_files(MODEL, FILES)

        state.set_status(
            MODEL,
            "config.json",
            "downloading",
            increment_attempts=True,
        )

        state.register_files(MODEL, FILES)

        row = state.get_file(
            MODEL,
            "config.json",
        )

        assert row["status"] == "downloading"
        assert row["attempts"] == 1


def test_repository_summary(tmp_path):

    with AcquisitionState(
        tmp_path / "state.sqlite3"
    ) as state:

        state.register_files(MODEL, FILES)

        state.set_status(
            MODEL,
            "config.json",
            "verified",
            sha256="b" * 64,
        )

        summary = state.repository_summary(MODEL)

        assert summary["total_files"] == 2
        assert summary["total_bytes"] == 1000
        assert summary["verified_files"] == 1
        assert summary["verified_bytes"] == 100
        assert summary["statuses"]["pending"] == 1
        assert summary["repository_verified"] is False

        state.set_status(
            MODEL,
            "weights.bin",
            "verified",
            sha256="c" * 64,
        )

        summary = state.repository_summary(MODEL)

        assert summary["repository_verified"] is True


def test_invalid_status_rejected(tmp_path):

    with AcquisitionState(
        tmp_path / "state.sqlite3"
    ) as state:

        state.register_files(MODEL, FILES)

        with pytest.raises(ValueError):

            state.set_status(
                MODEL,
                "config.json",
                "invalid",
            )
