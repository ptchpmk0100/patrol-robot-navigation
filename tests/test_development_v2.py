import json
import stat
from pathlib import Path

import pytest

from mobile_fusion.industrial.development_v2 import (
    DEVELOPMENT_ENTRIES,
    load_or_create_sealed_manifest,
)
from mobile_fusion.industrial.generated import GENERATOR_VERSION


def _manifest(entries: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "entries": entries,
        "orders": ["bay_a", "bay_c"],
    }


def test_existing_sealed_manifest_rejects_duplicate_or_development_seeds(tmp_path: Path):
    path = tmp_path / "sealed.json"
    development_seed = DEVELOPMENT_ENTRIES[0]["seed"]
    path.write_text(json.dumps(_manifest([
        {"seed": development_seed, "family": "parallel"},
        {"seed": development_seed, "family": "cross"},
        {"seed": 200_003, "family": "islands"},
    ])))
    path.chmod(0o600)

    with pytest.raises(RuntimeError, match="seed"):
        load_or_create_sealed_manifest(path, 3)


def test_existing_sealed_manifest_requires_known_family_coverage(tmp_path: Path):
    path = tmp_path / "sealed.json"
    path.write_text(json.dumps(_manifest([
        {"seed": 200_001, "family": "parallel"},
        {"seed": 200_002, "family": "parallel"},
        {"seed": 200_003, "family": "parallel"},
    ])))
    path.chmod(0o600)

    with pytest.raises(RuntimeError, match="family coverage"):
        load_or_create_sealed_manifest(path, 3)


def test_new_sealed_manifest_is_private_and_contract_complete(tmp_path: Path):
    path = tmp_path / "sealed.json"

    manifest = load_or_create_sealed_manifest(path, 6)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert set(manifest) == {"schema_version", "generator_version", "entries", "orders"}
    assert len({entry["seed"] for entry in manifest["entries"]}) == 6
    assert {entry["family"] for entry in manifest["entries"]} == {
        "parallel", "cross", "islands"
    }
