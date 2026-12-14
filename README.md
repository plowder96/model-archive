# Model Archive

A Python application for acquiring, verifying, and preserving open-weight AI model repositories from Hugging Face.

## Overview

Model Archive is a personal archival project intended to preserve access to model weights and the supporting artifacts necessary for future inference, research, and experimentation. The project emphasizes reproducibility, data integrity, recoverability, and long-term storage rather than model execution.

Each repository is intended to be archived at an exact Git commit revision, including weights, configuration files, tokenizers, model cards, license documents, and other files present at that revision. Archiving a repository does not grant rights beyond its applicable license.

## Current status

**Development checkpoint: Phases A–C complete; Phase D pending.**

Implemented and validated:

- Hugging Face API connectivity and repository inspection.
- Repository and file metadata represented by Python dataclasses.
- Retrieval of exact commit revisions, file sizes, Git blob identifiers, and source SHA-256 hashes where available.
- Persistent JSON repository manifests.
- Prioritized catalog inspection and aggregate capacity reporting.
- Revision-locked acquisition inventory (generated from the completed catalog audit).
- Initial automated tests for repository size calculations and catalog behavior.

The application does not yet download model weights, verify downloaded file contents, or manage production acquisition jobs.

### Inventory baseline

| Category | Repositories | Logical size (decimal TB, approximate) |
| --- | ---: | ---: |
| Validation | 1 | 0.001 |
| Frontier | 10 | 13.886 |
| Mid-tier | 8 | 0.813 |
| Specialized | 8 | 0.765 |
| **Total** | **27** | **15.465** |

The initial audit reported zero failed inspections and zero unknown file sizes. The exact combined size is 15,465,343,180,180 bytes. Two repositories require manual access approval; successful metadata inspection does not imply download authorization.

The nominal 24 TB drive budget reserves 10% of raw capacity, leaving 21.6 TB for acquisition and approximately 6.135 TB of unallocated budget after the initial inventory. Actual filesystem consumption and temporary transfer overhead have not yet been measured.

## Hardware and operating environment

| Component | Configuration |
| --- | --- |
| Host | Raspberry Pi 4 Model B, 2 GB RAM |
| OS | Raspberry Pi OS Lite, 64-bit |
| Application storage | 64 GB microSD card |
| Archive storage | Seagate Expansion Desktop 24 TB external HDD |
| Storage interface | USB 3.0, USB mass storage driver |
| Network | Gigabit Ethernet |
| Cooling | CPU heatsink and case fan |
| Archive filesystem | Btrfs (selected; formatting pending) |
| Planned archive mount | `/mnt/archive` |

Btrfs was selected for native data checksums, metadata duplication, and periodic scrubbing. The intended configuration uses single-copy file data and duplicated metadata. A single HDD cannot provide independent backup redundancy.

A separate Python thermal monitoring service runs on the Pi under systemd. Its automated SMART self-test abort mechanism has been validated using a simulated critical-temperature event. It is not yet integrated with model acquisition. The extended SMART self-test and final storage commissioning are separate from this application.

## Technology stack

- Python 3.13 (development environment)
- `huggingface_hub` and its transfer dependencies
- Python standard library: `dataclasses`, `argparse`, `json`, `pathlib`, and `logging`
- `pytest` for automated testing
- Git for source control
- Planned: SQLite for persistent acquisition state, `hashlib` for integrity verification, and systemd for service supervision

## Project structure

```text
model-archive/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── models.json
│   ├── models.lock.json
│   └── additional_models.json
├── src/
│   ├── __init__.py
│   ├── domain.py
│   ├── inventory.py
│   └── catalog.py
├── tests/
│   ├── __init__.py
│   ├── test_inventory.py
│   └── test_catalog.py
└── state/                         # Generated; excluded from Git
    ├── catalog_report.json
    └── manifests/
        └── publisher/model/revision/manifest.json
```

### Module responsibilities

| Module | Responsibility |
| --- | --- |
| `domain.py` | Immutable repository and file data models; calculated file counts and sizes |
| `inventory.py` | Individual repository inspection, manifest generation, and CLI |
| `catalog.py` | Prioritized bulk inspection, failure reporting, and capacity calculations |

`models.json` defines desired acquisition targets. `models.lock.json` records exact approved commit revisions. The downloader will consume the locked inventory rather than mutable branch references. `additional_models.json` is a supplemental input used to assemble the inventory.

## Setup

Run the following commands from the project root on a Linux host with Python, pip, and venv support installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency versions in `requirements.txt` were captured from the Pi development environment. Network access is required for live repository inspection. Public ungated repositories can generally be inspected without authentication. Gated downloads will require an authorized Hugging Face account and appropriate credentials. Never commit access tokens.

## Usage

### Inspect an individual repository

```bash
python -m src.inventory Qwen/Qwen2.5-0.5B
```

Inspect an exact commit instead of the default `main` branch:

```bash
python -m src.inventory Qwen/Qwen2.5-0.5B \
  --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
```

The command reports repository identity, revision, license, access classification, file count, storage size, and source hash availability. It writes a manifest to:

```text
state/manifests/<publisher>/<model>/<revision>/manifest.json
```

### Inspect the production catalog

```bash
python -m src.catalog
```

The catalog reads enabled entries from `config/models.json`, processes them in ascending priority order, generates individual manifests, and writes an aggregate report to:

```text
state/catalog_report.json
```

```bash
cat state/catalog_report.json
```

An incomplete inspection returns a nonzero exit status. Neither inspection command downloads model weights.

### Run tests

```bash
python -m pytest -v
```

The Phase C baseline consists of five unit tests covering repository byte totals, file counts, unknown sizes, priority ordering, and exclusion of disabled catalog entries. These tests do not require an internet connection or the archive HDD.

## Architecture

```text
config/models.json
        |
        v
    catalog.py --> inventory.py --> Hugging Face API
                        |
                     domain.py
                        |
                        v
              Repository manifests
                        + catalog report
                        |
                 Reviewed lock file
                        |
                        v
              Download engine (planned)
                        |
              Integrity verification (planned)
                        |
                  Btrfs archive
```

## Integrity and operational safety

The planned archive uses complementary integrity mechanisms:

1. SMART diagnostics for physical drive health and temperature monitoring.
2. Btrfs checksums and periodic scrubbing for filesystem-level corruption detection.
3. Application-level verification of expected file sizes, published SHA-256 hashes, and applicable Git blob identifiers, plus locally generated SHA-256 manifests for future audits.

A completed download will not be considered verified until the required integrity checks pass. Git blob identifiers are not ordinary file SHA-256 checksums; LFS files must be checked against the appropriate content hash where available.

Production acquisition must verify the intended HDD mount, preserve a free-space reserve, keep transfer caches off the microSD card, and respond to excessive temperatures. These safeguards are planned, not implemented in the acquisition application at this checkpoint.

## Development roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| A | Development environment and API connectivity | Complete |
| B | Repository inspection and capacity estimation | Complete |
| C | Model inventory and revision locking | Complete |
| D | File-level download engine | Next |
| E | Integrity verification and checksum manifests | Planned |
| F | Persistent acquisition state and retry handling | Planned |
| G | Storage and thermal safeguards | Planned |
| H | Automated tests and service deployment | Planned |
| I | Representative model acquisition | Planned |
| J | Bulk acquisition | Planned |

## Known limitations

- Repository metadata availability does not guarantee that files remain downloadable.
- Two manually gated repositories require access approval.
- Actual transfer speeds, interruption recovery, and production disk usage remain untested.
- The archive currently has no independent backup drive.
- Generated manifests and reports reside under `state/` and are excluded from Git; they should be preserved separately when the archive is commissioned.
- The project archives repository snapshots, not complete Git histories or necessarily every external runtime dependency.

## License

No license has been selected for the application source code. Archived model artifacts remain subject to their respective publisher licenses.
