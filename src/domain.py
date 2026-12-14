from dataclasses import dataclass


@dataclass(frozen=True)
class RepositoryFile:
    path: str
    size: int | None
    blob_id: str | None
    sha256: str | None


@dataclass(frozen=True)
class RepositoryManifest:
    repo_id: str
    revision: str
    source_url: str
    inspected_at: str
    private: bool
    gated: bool | str
    license: str | None
    files: tuple[RepositoryFile, ...]

    @property
    def total_bytes(self) -> int:
        return sum(
            file.size
            for file in self.files
            if file.size is not None
        )

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def unknown_sizes(self) -> int:
        return sum(
            1 for file in self.files
            if file.size is None
        )

