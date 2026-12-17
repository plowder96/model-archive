import subprocess
import sys

import pytest

from src import supervisor

from src.supervisor import (
    SafetyShutdown,
    WorkerError,
    run_supervised,
)


def safe():
    return True


def test_successful_worker():

    result = run_supervised(
        [
            sys.executable,
            "-c",
            "pass",
        ],
        safe,
        interval=0.05,
    )

    assert result == 0


def test_failed_worker():

    with pytest.raises(WorkerError):

        run_supervised(
            [
                sys.executable,
                "-c",
                "raise SystemExit(2)",
            ],
            safe,
            interval=0.05,
        )


def test_preflight_failure_prevents_launch(
    monkeypatch,
):

    def unsafe():

        raise RuntimeError(
            "Simulated unsafe temperature"
        )

    def unexpected_launch(*args, **kwargs):

        pytest.fail(
            "Unsafe worker was launched"
        )

    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        unexpected_launch,
    )

    with pytest.raises(SafetyShutdown):

        run_supervised(
            [sys.executable, "-c", "pass"],
            unsafe,
        )


def test_active_safety_failure_stops_worker(
    monkeypatch,
):

    processes = []
    calls = 0

    original_popen = subprocess.Popen

    def record_process(*args, **kwargs):

        process = original_popen(
            *args,
            **kwargs,
        )

        processes.append(process)

        return process

    def safety_check():

        nonlocal calls

        calls += 1

        if calls >= 3:

            raise RuntimeError(
                "Simulated thermal cutoff"
            )

    monkeypatch.setattr(
        supervisor.subprocess,
        "Popen",
        record_process,
    )

    with pytest.raises(SafetyShutdown):

        run_supervised(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
            ],
            safety_check,
            interval=0.05,
        )

    assert len(processes) == 1

    assert processes[0].poll() is not None

    assert not supervisor.process_group_exists(
        processes[0].pid
    )


def test_invalid_interval_rejected():

    with pytest.raises(ValueError):

        run_supervised(
            [sys.executable, "-c", "pass"],
            safe,
            interval=0,
        )
