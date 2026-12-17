import logging
import os
import signal
import subprocess
import time

from collections.abc import Callable


CHECK_INTERVAL = 5
TERMINATION_GRACE = 10

logger = logging.getLogger("supervisor")


class SafetyShutdown(RuntimeError):
    pass


class WorkerError(RuntimeError):
    pass


# -------------------------------------------
# Process group management
# -------------------------------------------

def process_group_exists(
    group_id: int,
) -> bool:

    try:
        os.killpg(group_id, 0)

    except ProcessLookupError:
        return False

    return True


def stop_worker(
    process: subprocess.Popen,
) -> None:

    group_id = process.pid

    logger.warning(
        "Stopping worker process group %s",
        group_id,
    )

    try:

        os.killpg(group_id, signal.SIGTERM)

    except ProcessLookupError:

        process.wait()
        return

    deadline = (
        time.monotonic() + TERMINATION_GRACE
    )

    while time.monotonic() < deadline:

        process.poll()

        if not process_group_exists(group_id):
            break

        time.sleep(0.2)

    if process_group_exists(group_id):

        logger.warning(
            "Worker group did not stop; sending SIGKILL"
        )

        try:

            os.killpg(group_id, signal.SIGKILL)

        except ProcessLookupError:
            pass

    try:
        process.wait(timeout=TERMINATION_GRACE)
    except subprocess.TimeoutExpired as exc:
        raise SafetyShutdown("Worker process cleanup timed out") from exc

    if process_group_exists(group_id):
        raise SafetyShutdown(
            "Worker process group cleanup unconfirmed"
        )


# -------------------------------------------
# Supervised execution
# -------------------------------------------

def run_supervised(
    command: list[str],
    safety_check: Callable[[], object],
    *,
    interval: float = CHECK_INTERVAL,
    env: dict[str, str] | None = None,
) -> int:

    if interval <= 0:
        raise ValueError(
            "Supervision interval must be positive"
        )

    # Verify safety before launching the worker.

    try:

        safety_check()

    except Exception as exc:

        raise SafetyShutdown(
            f"Preflight safety check failed: {exc}"
        ) from exc

    process = subprocess.Popen(
        command,
        env=env,
        start_new_session=True,
    )

    logger.info(
        "Worker started: PID %s",
        process.pid,
    )

    try:

        while True:

            # Check safety before accepting completion.

            try:

                safety_check()

            except Exception as exc:

                raise SafetyShutdown(
                    f"Active safety check failed: {exc}"
                ) from exc

            returncode = process.poll()

            if returncode is not None:

                if process_group_exists(process.pid):

                    stop_worker(process)

                    raise WorkerError(
                        "Worker left descendant processes"
                    )

                if returncode != 0:

                    raise WorkerError(
                        f"Worker exited with code {returncode}"
                    )

                logger.info(
                    "Worker completed successfully"
                )

                return returncode

            time.sleep(interval)

    except BaseException:

        stop_worker(process)
        raise
