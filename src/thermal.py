import argparse
import json
import math
import stat
import time

from pathlib import Path


STATUS_PATH = Path(
    "/run/archive-monitor/status.json"
)

EXPECTED_MODEL = "ST24000DM001-3YJ103"
EXPECTED_SERIAL = "K5Y00SGJ"

WARNING_TEMP = 45
STOP_TEMP = 50
RECOVERY_TEMP = 47

MAX_HEARTBEAT_AGE = 100


class ThermalSafetyError(RuntimeError):
    pass


# -------------------------------------------
# Heartbeat loading
# -------------------------------------------

def read_heartbeat(
    path: Path = STATUS_PATH,
) -> dict:

    try:

        directory = path.parent.lstat()
        info = path.lstat()

        if not stat.S_ISDIR(directory.st_mode):
            raise ThermalSafetyError(
                "Invalid heartbeat directory"
            )

        if not stat.S_ISREG(info.st_mode):
            raise ThermalSafetyError(
                "Heartbeat is not a regular file"
            )

        if directory.st_uid != 0 or info.st_uid != 0:
            raise ThermalSafetyError(
                "Heartbeat is not root-owned"
            )

        if (
            directory.st_mode & 0o022
            or info.st_mode & 0o022
        ):
            raise ThermalSafetyError(
                "Unsafe heartbeat permissions"
            )

        if info.st_size > 16_384:
            raise ThermalSafetyError(
                "Heartbeat exceeds expected size"
            )

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

    except (OSError, ValueError) as exc:

        raise ThermalSafetyError(
            "Unable to read thermal heartbeat"
        ) from exc

    if not isinstance(data, dict):
        raise ThermalSafetyError(
            "Invalid heartbeat structure"
        )

    return data


# -------------------------------------------
# Heartbeat validation
# -------------------------------------------

def validate_heartbeat(
    data: dict,
    *,
    now: float | None = None,
    starting: bool = False,
) -> dict:

    if now is None:
        now = time.monotonic()

    if data.get("schema_version") != 1:
        raise ThermalSafetyError(
            "Unsupported heartbeat schema"
        )

    timestamp = data.get("monotonic_seconds")

    if (
        type(timestamp) not in (int, float)
        or not math.isfinite(timestamp)
    ):
        raise ThermalSafetyError(
            "Invalid heartbeat timestamp"
        )

    age = now - timestamp

    if age < 0:
        raise ThermalSafetyError(
            "Heartbeat timestamp is in the future"
        )

    if age > MAX_HEARTBEAT_AGE:
        raise ThermalSafetyError(
            f"Stale thermal heartbeat: {age:.1f}s"
        )

    if data.get("model") != EXPECTED_MODEL:
        raise ThermalSafetyError(
            "Unexpected monitored HDD model"
        )

    if data.get("serial") != EXPECTED_SERIAL:
        raise ThermalSafetyError(
            "Unexpected monitored HDD serial"
        )

    if data.get("measurement_valid") is not True:
        raise ThermalSafetyError(
            "Temperature measurement unavailable"
        )

    temperature = data.get("temperature_c")

    if (
        type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 100
    ):
        raise ThermalSafetyError(
            "Invalid HDD temperature"
        )

    if temperature >= STOP_TEMP:
        raise ThermalSafetyError(
            f"HDD temperature too high: {temperature} C"
        )

    if data.get("acquisition_blocked") is not False:
        raise ThermalSafetyError(
            "Thermal monitor has blocked acquisition"
        )

    if data.get("status") not in {"normal", "warning"}:
        raise ThermalSafetyError(
            "Unexpected thermal monitor status"
        )

    if starting and temperature > RECOVERY_TEMP:
        raise ThermalSafetyError(
            "HDD has not reached the safe restart temperature"
        )

    return {
        "temperature_c": temperature,
        "heartbeat_age_seconds": round(age, 2),
        "warning": temperature >= WARNING_TEMP,
        "safe": True,
    }


# -------------------------------------------
# Integrated thermal guard
# -------------------------------------------

def validate_thermal(
    path: Path = STATUS_PATH,
    *,
    starting: bool = False,
) -> dict:

    data = read_heartbeat(path)

    return validate_heartbeat(
        data,
        starting=starting,
    )


# -------------------------------------------
# Command-line interface
# -------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Validate archive thermal safety"
    )

    parser.add_argument(
        "--starting",
        action="store_true",
        help="Apply safe startup temperature",
    )

    args = parser.parse_args()

    try:

        report = validate_thermal(
            starting=args.starting
        )

        print(json.dumps(report, indent=2))

        print("\nThermal validation passed")

    except ThermalSafetyError as exc:

        print(f"THERMAL SAFETY ERROR: {exc}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
