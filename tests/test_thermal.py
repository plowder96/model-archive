import pytest

from src import thermal

from src.thermal import (
    ThermalSafetyError,
    validate_heartbeat,
)


NOW = 1000.0


@pytest.fixture
def heartbeat():

    return {
        "schema_version": 1,
        "model": thermal.EXPECTED_MODEL,
        "serial": thermal.EXPECTED_SERIAL,
        "temperature_c": 42,
        "measurement_valid": True,
        "monotonic_seconds": 980.0,
        "status": "normal",
        "acquisition_blocked": False,
    }


def test_normal_temperature_accepted(heartbeat):

    result = validate_heartbeat(
        heartbeat,
        now=NOW,
    )

    assert result["safe"] is True
    assert result["warning"] is False
    assert result["heartbeat_age_seconds"] == 20


def test_warning_temperature_accepted(heartbeat):

    heartbeat["temperature_c"] = 48
    heartbeat["status"] = "warning"

    result = validate_heartbeat(
        heartbeat,
        now=NOW,
    )

    assert result["safe"] is True
    assert result["warning"] is True


def test_cutoff_temperature_rejected(heartbeat):

    heartbeat["temperature_c"] = 50

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_stale_heartbeat_rejected(heartbeat):

    heartbeat["monotonic_seconds"] = 800

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_future_heartbeat_rejected(heartbeat):

    heartbeat["monotonic_seconds"] = 1100

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_incorrect_model_rejected(heartbeat):

    heartbeat["model"] = "wrong-model"

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_incorrect_serial_rejected(heartbeat):

    heartbeat["serial"] = "wrong-serial"

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_invalid_measurement_rejected(heartbeat):

    heartbeat["measurement_valid"] = False

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_missing_temperature_rejected(heartbeat):

    heartbeat["temperature_c"] = None

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_blocked_acquisition_rejected(heartbeat):

    heartbeat["temperature_c"] = 48
    heartbeat["acquisition_blocked"] = True
    heartbeat["status"] = "blocked"

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )


def test_restart_above_recovery_rejected(heartbeat):

    heartbeat["temperature_c"] = 48

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
            starting=True,
        )


def test_restart_at_recovery_accepted(heartbeat):

    heartbeat["temperature_c"] = 47
    heartbeat["status"] = "warning"

    result = validate_heartbeat(
        heartbeat,
        now=NOW,
        starting=True,
    )

    assert result["safe"] is True


def test_missing_heartbeat_rejected(tmp_path):

    with pytest.raises(ThermalSafetyError):

        thermal.read_heartbeat(
            tmp_path / "missing.json"
        )


def test_nonfinite_temperature_rejected(heartbeat):

    heartbeat["temperature_c"] = float("nan")

    with pytest.raises(ThermalSafetyError):

        validate_heartbeat(
            heartbeat,
            now=NOW,
        )
