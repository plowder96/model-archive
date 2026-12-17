"""Internal production worker entry point, invoked by production_runtime.

Download and verification run in a child process so the supervisor can
interrupt either operation. This is not a public acquisition CLI.
"""

import argparse
import json
import os
from pathlib import Path

from src.production_runtime import (
    CONTROL_ROOT,
    OPERATIONS,
    runtime_check,
    worker_environment,
)


def execute_request(request: dict) -> dict:
    operation = request["operation"]
    if operation not in OPERATIONS:
        raise ValueError("Unknown worker operation")
    config = request["config"]
    model = request["model"]
    file = request["file"]
    force = request["force_download"]
    if type(force) is not bool or (force and operation != "download"):
        raise ValueError("Invalid force flag")
    if type(file["size"]) is not int or file["size"] < 0:
        raise ValueError("Invalid file size")

    # Check the execution gate and all destinations again in the child.
    paths = runtime_check(
        config, model, file,
        required_file_bytes=file["size"] if operation == "download" else 0,
    )
    expected_env = worker_environment(paths)
    for name in (
        "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE",
        "HF_ASSETS_CACHE", "HUGGINGFACE_ASSETS_CACHE",
        "TMPDIR", "TEMP", "TMP", "HF_XET_HIGH_PERFORMANCE",
        "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES",
    ):
        if os.environ.get(name) != expected_env[name]:
            raise RuntimeError(f"Unexpected worker environment: {name}")

    # Import HF-dependent modules only after the environment check.
    from src.downloader import (
        download_file, load_locked_models, select_model, load_manifest,
    )
    from src.verification import verify_file

    locked_model = select_model(load_locked_models(), model["repo_id"])
    if locked_model != model:
        raise RuntimeError("Locked model changed")
    manifest = load_manifest(locked_model)
    if file not in manifest["files"]:
        raise RuntimeError("Locked manifest file changed")

    if operation == "download":
        path = download_file(
            model=model, file=file, destination=paths.repository,
            force_download=force,
        )
        return {
            "operation": operation,
            "path": file["path"],
            "size": path.stat().st_size,
        }

    result = verify_file(file, paths.repository)
    return {"operation": operation, **result}


def main():
    parser = argparse.ArgumentParser(description="Internal supervised production worker")
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    path = args.request
    if (
        path.name != "request.json"
        or not path.parent.name.startswith("worker-")
        or path.parent.parent.resolve() != CONTROL_ROOT.resolve()
        or path.parent.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 65536
    ):
        parser.error("Invalid internal request path")
    result = execute_request(json.loads(path.read_text(encoding="utf-8")))
    response = path.parent / "response.json"
    with response.open("x", encoding="utf-8") as output:
        json.dump(result, output)


if __name__ == "__main__":
    main()
