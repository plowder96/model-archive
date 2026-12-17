import copy
import json
import shutil

import pytest

from src import storage

from src.storage import (
    StorageSafetyError,
    load_storage_config,
    validate_production_config,
    validate_archive_mount,
    validate_archive_path,
    calculate_required_space,
    validate_capacity,
)


TEST_UUID = (
    "12345678-1234-1234-1234-123456789abc"
)


@pytest.fixture
def config(tmp_path):

    return {
        "schema_version": 1,
        "production_enabled": True,
        "archive": {
            "mount_point": str(tmp_path),
            "filesystem": "btrfs",
            "uuid": TEST_UUID,
            "reserve_ratio": 0.10,
            "download_space_multiplier": 2,
            "working_buffer_bytes": 100,
        },
    }


@pytest.fixture
def valid_mount(config, monkeypatch):

    archive = config["archive"]

    info = {
        "target": archive["mount_point"],
        "source": "/dev/sda1",
        "fstype": "btrfs",
        "uuid": TEST_UUID,
        "options": "rw,relatime",
    }

    monkeypatch.setattr(
        storage.os,
        "path",
        storage.os.path,
    )

    monkeypatch.setattr(
        storage.os.path,
        "ismount",
        lambda path: True,
    )

    monkeypatch.setattr(
        storage,
        "read_mount_info",
        lambda path: info,
    )

    return info


def test_load_storage_config(
    tmp_path,
    config,
):

    path = tmp_path / "storage.json"

    path.write_text(
        json.dumps(config)
    )

    assert load_storage_config(path) == config


def test_production_disabled(config):

    config["production_enabled"] = False

    with pytest.raises(StorageSafetyError):

        validate_production_config(config)


def test_missing_uuid_rejected(config):

    config["archive"]["uuid"] = None

    with pytest.raises(StorageSafetyError):

        validate_production_config(config)


def test_invalid_uuid_rejected(config):

    config["archive"]["uuid"] = "invalid"

    with pytest.raises(StorageSafetyError):

        validate_production_config(config)


def test_unmounted_archive_rejected(
    config,
    monkeypatch,
):

    monkeypatch.setattr(
        storage.os.path,
        "ismount",
        lambda path: False,
    )

    with pytest.raises(StorageSafetyError):

        validate_archive_mount(config)


def test_valid_mount_accepted(
    config,
    valid_mount,
):

    path = validate_archive_mount(config)

    assert str(path) == (
        config["archive"]["mount_point"]
    )


def test_wrong_filesystem_rejected(
    config,
    valid_mount,
):

    valid_mount["fstype"] = "ext4"

    with pytest.raises(StorageSafetyError):

        validate_archive_mount(config)


def test_wrong_uuid_rejected(
    config,
    valid_mount,
):

    valid_mount["uuid"] = (
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    )

    with pytest.raises(StorageSafetyError):

        validate_archive_mount(config)


def test_read_only_mount_rejected(
    config,
    valid_mount,
):

    valid_mount["options"] = "ro,relatime"

    with pytest.raises(StorageSafetyError):

        validate_archive_mount(config)


def test_archive_destination_accepted(tmp_path):

    destination = (
        tmp_path / "models" / "test" / "model"
    )

    result = validate_archive_path(
        tmp_path,
        destination,
    )

    assert result == destination.resolve()


def test_destination_outside_archive_rejected(
    tmp_path,
):

    archive = tmp_path / "archive"
    archive.mkdir()

    destination = tmp_path / "outside"

    with pytest.raises(StorageSafetyError):

        validate_archive_path(
            archive,
            destination,
        )


def test_symbolic_link_rejected(tmp_path):

    archive = tmp_path / "archive"
    archive.mkdir()

    outside = tmp_path / "outside"
    outside.mkdir()

    link = archive / "models"

    link.symlink_to(
        outside,
        target_is_directory=True,
    )

    with pytest.raises(StorageSafetyError):

        validate_archive_path(
            archive,
            link / "model",
        )


def test_required_space_calculation(config):

    result = calculate_required_space(
        config,
        total_bytes=10_000,
        file_bytes=500,
    )

    assert result["reserve_bytes"] == 1_000

    assert result["transfer_bytes"] == 1_000

    assert result["buffer_bytes"] == 100

    assert result["required_bytes"] == 2_100


def test_sufficient_capacity_accepted(
    config,
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        storage.shutil,
        "disk_usage",
        lambda path: shutil._ntuple_diskusage(
            10_000,
            5_000,
            5_000,
        ),
    )

    result = validate_capacity(
        config,
        tmp_path,
        file_bytes=500,
    )

    assert result["free_bytes"] == 5_000


def test_insufficient_capacity_rejected(
    config,
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        storage.shutil,
        "disk_usage",
        lambda path: shutil._ntuple_diskusage(
            10_000,
            8_000,
            2_000,
        ),
    )

    with pytest.raises(StorageSafetyError):

        validate_capacity(
            config,
            tmp_path,
            file_bytes=500,
        )


def test_negative_file_size_rejected(config):

    with pytest.raises(StorageSafetyError):

        calculate_required_space(
            config,
            total_bytes=10_000,
            file_bytes=-1,
        )
