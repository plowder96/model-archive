import sqlite3

from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT / "state" / "acquisition.sqlite3"
)

VALID_STATUSES = {
    "pending",
    "downloading",
    "downloaded",
    "verifying",
    "verified",
    "retrying",
    "paused",
    "failed",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AcquisitionState:

    def __init__(self, path: Path = DATABASE_PATH):

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.connection = sqlite3.connect(
            path,
            timeout=10,
        )

        self.connection.row_factory = sqlite3.Row

        self.connection.execute(
            "PRAGMA journal_mode=WAL"
        )

        self.connection.execute(
            "PRAGMA synchronous=FULL"
        )

        self._initialize_schema()

    def _initialize_schema(self):

        with self.connection:

            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    repo_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT,
                    error TEXT,
                    updated_at TEXT NOT NULL,

                    PRIMARY KEY (
                        repo_id,
                        revision,
                        path
                    )
                )
            """)

    def register_files(
        self,
        model: dict,
        files: list[dict],
    ) -> None:

        with self.connection:

            for file in files:

                self.connection.execute("""
                    INSERT INTO files (
                        repo_id,
                        revision,
                        path,
                        size,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (
                        repo_id,
                        revision,
                        path
                    ) DO NOTHING
                """, (
                    model["repo_id"],
                    model["revision"],
                    file["path"],
                    file["size"],
                    utc_now(),
                ))

                row = self.get_file(
                    model,
                    file["path"],
                )

                if row["size"] != file["size"]:
                    raise ValueError(
                        "Registered file size conflicts "
                        "with source manifest"
                    )

    def get_file(
        self,
        model: dict,
        filename: str,
    ):

        return self.connection.execute("""
            SELECT *
            FROM files
            WHERE repo_id = ?
              AND revision = ?
              AND path = ?
        """, (
            model["repo_id"],
            model["revision"],
            filename,
        )).fetchone()

    def set_status(
        self,
        model: dict,
        filename: str,
        status: str,
        *,
        sha256: str | None = None,
        error: str | None = None,
        increment_attempts: bool = False,
    ) -> None:

        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid acquisition status: {status}"
            )

        if status == "verified" and not sha256:
            raise ValueError(
                "Verified state requires SHA-256"
            )

        with self.connection:

            cursor = self.connection.execute("""
                UPDATE files
                SET status = ?,
                    sha256 = ?,
                    error = ?,
                    attempts = attempts + ?,
                    updated_at = ?
                WHERE repo_id = ?
                  AND revision = ?
                  AND path = ?
            """, (
                status,
                sha256 if status == "verified" else None,
                error,
                int(increment_attempts),
                utc_now(),
                model["repo_id"],
                model["revision"],
                filename,
            ))

            if cursor.rowcount != 1:
                raise KeyError(
                    f"Unregistered file: {filename}"
                )

    def repository_summary(
        self,
        model: dict,
    ) -> dict:

        rows = self.connection.execute("""
            SELECT
                status,
                COUNT(*) AS file_count,
                SUM(size) AS total_bytes
            FROM files
            WHERE repo_id = ?
              AND revision = ?
            GROUP BY status
        """, (
            model["repo_id"],
            model["revision"],
        )).fetchall()

        counts = {
            status: 0
            for status in sorted(VALID_STATUSES)
        }

        total_files = 0
        total_bytes = 0
        verified_bytes = 0

        for row in rows:

            counts[row["status"]] = row["file_count"]

            total_files += row["file_count"]
            total_bytes += row["total_bytes"]

            if row["status"] == "verified":
                verified_bytes += row["total_bytes"]

        return {
            "repo_id": model["repo_id"],
            "revision": model["revision"],
            "total_files": total_files,
            "total_bytes": total_bytes,
            "verified_files": counts["verified"],
            "verified_bytes": verified_bytes,
            "statuses": counts,
            "repository_verified": (
                total_files > 0
                and counts["verified"] == total_files
            ),
        }

    def close(self):

        self.connection.close()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
