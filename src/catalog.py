import json
import logging

from pathlib import Path

from src.inventory import (
    inspect_repository,
    save_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "config" / "models.json"
REPORT_PATH = PROJECT_ROOT / "state" / "catalog_report.json"

RAW_CAPACITY = 24_000_000_000_000
RESERVE_RATIO = 0.10


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger("catalog")


def load_catalog(path: Path) -> list[dict]:

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported catalog schema")

    models = [
        model
        for model in data["models"]
        if model.get("enabled", True)
    ]

    return sorted(
        models,
        key=lambda model: model["priority"],
    )


def inspect_catalog(models: list[dict]) -> dict:

    successful = []
    failed = []

    for model in models:

        repo_id = model["repo_id"]

        logger.info("Inspecting %s", repo_id)

        try:
            manifest = inspect_repository(
                repo_id=repo_id,
                revision=model.get("revision", "main"),
            )

            path = save_manifest(manifest)

            successful.append({
                "repo_id": manifest.repo_id,
                "revision": manifest.revision,
                "category": model["category"],
                "priority": model["priority"],
                "license": manifest.license,
                "private": manifest.private,
                "gated": manifest.gated,
                "total_bytes": manifest.total_bytes,
                "file_count": manifest.file_count,
                "unknown_sizes": manifest.unknown_sizes,
                "manifest_path": str(
                    path.relative_to(PROJECT_ROOT)
                ),
            })

        except Exception as exc:

            logger.error(
                "Inspection failed for %s: %s",
                repo_id,
                type(exc).__name__,
            )

            failed.append({
                "repo_id": repo_id,
                "error_type": type(exc).__name__,
            })

    total_bytes = sum(
        model["total_bytes"]
        for model in successful
    )

    unknown_sizes = sum(
        model["unknown_sizes"]
        for model in successful
    )

    capacity_budget = int(
        RAW_CAPACITY * (1 - RESERVE_RATIO)
    )

    return {
        "schema_version": 1,
        "repositories_requested": len(models),
        "repositories_inspected": len(successful),
        "repositories_failed": len(failed),
        "total_known_bytes": total_bytes,
        "unknown_file_sizes": unknown_sizes,
        "capacity_budget_bytes": capacity_budget,
        "remaining_budget_bytes": (
            capacity_budget - total_bytes
        ),
        "inventory_complete": (
            not failed and unknown_sizes == 0
        ),
        "repositories": successful,
        "failures": failed,
    }


def save_report(report: dict) -> None:

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = REPORT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(REPORT_PATH)


def print_report(report: dict) -> None:

    print("\nCatalog summary")
    print("-" * 40)

    print(
        "Repositories requested:",
        report["repositories_requested"],
    )

    print(
        "Repositories inspected:",
        report["repositories_inspected"],
    )

    print(
        "Repositories failed:",
        report["repositories_failed"],
    )

    print(
        "Unknown file sizes:",
        report["unknown_file_sizes"],
    )

    print(
        f"Total known GB: "
        f"{report['total_known_bytes'] / 1e9:.4f}"
    )

    print(
        f"Capacity budget TB: "
        f"{report['capacity_budget_bytes'] / 1e12:.4f}"
    )

    print(
        f"Remaining budget TB: "
        f"{report['remaining_budget_bytes'] / 1e12:.4f}"
    )

    print(
        "Inventory complete:",
        report["inventory_complete"],
    )

    print(f"\nReport saved to: {REPORT_PATH}")


def main():

    models = load_catalog(CONFIG_PATH)

    report = inspect_catalog(models)

    save_report(report)

    print_report(report)

    if not report["inventory_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

