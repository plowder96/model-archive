import argparse

from src.downloader import (
    load_locked_models,
    select_model,
    load_manifest,
    select_files,
    repository_directory,
    validate_test_download,
    download_file,
)


def main():

    parser = argparse.ArgumentParser(
        description="Single-file development worker"
    )

    parser.add_argument("repo_id")
    parser.add_argument("filename")

    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    models = load_locked_models()

    model = select_model(
        models,
        args.repo_id,
    )

    manifest = load_manifest(model)

    files = select_files(
        manifest,
        [args.filename],
    )

    if len(files) != 1:
        raise RuntimeError(
            "Worker requires exactly one file"
        )

    file = files[0]

    validate_test_download([file])

    destination = repository_directory(model)

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    download_file(
        model=model,
        file=file,
        destination=destination,
        force_download=args.force,
    )


if __name__ == "__main__":
    main()
