import json

from src.catalog import load_catalog


def test_catalog_priority_order(tmp_path):

    config = {
        "schema_version": 1,
        "models": [
            {
                "repo_id": "test/second",
                "priority": 2,
                "enabled": True,
            },
            {
                "repo_id": "test/first",
                "priority": 1,
                "enabled": True,
            },
        ],
    }

    path = tmp_path / "models.json"
    path.write_text(json.dumps(config))

    models = load_catalog(path)

    assert models[0]["repo_id"] == "test/first"
    assert models[1]["repo_id"] == "test/second"


def test_disabled_models_excluded(tmp_path):

    config = {
        "schema_version": 1,
        "models": [
            {
                "repo_id": "test/enabled",
                "priority": 1,
                "enabled": True,
            },
            {
                "repo_id": "test/disabled",
                "priority": 2,
                "enabled": False,
            },
        ],
    }

    path = tmp_path / "models.json"
    path.write_text(json.dumps(config))

    models = load_catalog(path)

    assert len(models) == 1
    assert models[0]["repo_id"] == "test/enabled"

