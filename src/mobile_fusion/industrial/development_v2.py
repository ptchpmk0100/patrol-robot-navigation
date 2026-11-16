"""Run and prepare the generated-warehouse development evidence gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

from mobile_fusion.industrial.benchmark_v2 import (
    run_benchmark,
    write_inventory,
    write_reports,
)
from mobile_fusion.industrial.generated import FAMILIES, GENERATOR_VERSION


ROOT = Path(__file__).resolve().parents[3]
GUARDRAILS_PATH = ROOT / "acceptance" / "generated_guardrails.json"
# Private, gitignored, inside the project (PRD: files stay in this folder;
# /tmp may be wiped, which would orphan the published commitment hash).
DEFAULT_SEALED_PATH = ROOT / ".sealed" / "heldout-v2.json"
DEVELOPMENT_ENTRIES = (
    {"seed": 9001, "family": "parallel"},
    {"seed": 9011, "family": "cross"},
    {"seed": 9029, "family": "islands"},
    {"seed": 9041, "family": "parallel"},
    {"seed": 9059, "family": "cross"},
    {"seed": 9073, "family": "islands"},
    {"seed": 9091, "family": "parallel"},
    {"seed": 9103, "family": "cross"},
)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_sealed_manifest(manifest: object, world_count: int) -> dict:
    if not isinstance(manifest, dict) or set(manifest) != {
            "schema_version", "generator_version", "entries", "orders"}:
        raise RuntimeError("sealed manifest schema is invalid")
    if manifest["schema_version"] != 1:
        raise RuntimeError("sealed manifest schema version is invalid")
    if manifest["generator_version"] != GENERATOR_VERSION:
        raise RuntimeError("sealed manifest generator version is invalid")
    if manifest["orders"] != ["bay_a", "bay_c"]:
        raise RuntimeError("sealed manifest orders are invalid")
    entries = manifest["entries"]
    if not isinstance(entries, list) or len(entries) != world_count:
        raise RuntimeError("sealed manifest count is invalid")
    development_seeds = {entry["seed"] for entry in DEVELOPMENT_ENTRIES}
    seeds: set[int] = set()
    families: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"seed", "family"}:
            raise RuntimeError("sealed manifest entry schema is invalid")
        seed, family = entry["seed"], entry["family"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise RuntimeError("sealed manifest seed is invalid")
        if seed in seeds or seed in development_seeds:
            raise RuntimeError("sealed manifest seed is duplicated or overlaps development")
        if family not in FAMILIES:
            raise RuntimeError("sealed manifest family is unknown")
        seeds.add(seed)
        families.add(family)
    if families != set(FAMILIES):
        raise RuntimeError("sealed manifest family coverage is incomplete")
    return manifest


def load_or_create_sealed_manifest(path: Path, world_count: int) -> dict:
    """Load a private sealed manifest or create and validate a fresh one."""
    if path.is_file():
        if stat.S_IMODE(path.stat().st_mode) != 0o600:
            raise RuntimeError("sealed manifest permissions must be 0600")
        return _validate_sealed_manifest(json.loads(path.read_text()), world_count)
    development_seeds = {entry["seed"] for entry in DEVELOPMENT_ENTRIES}
    entries = []
    used = set(development_seeds)
    for index in range(world_count):
        seed = secrets.randbelow(2_000_000_000) + 100_000
        while seed in used:
            seed = secrets.randbelow(2_000_000_000) + 100_000
        used.add(seed)
        entries.append({"seed": seed, "family": FAMILIES[index % len(FAMILIES)]})
    manifest = {"schema_version": 1, "generator_version": GENERATOR_VERSION,
                "entries": entries, "orders": ["bay_a", "bay_c"]}
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return _validate_sealed_manifest(manifest, world_count)


def run_development(output: Path, *, workers: int, sealed_path: Path,
                    resume: bool = False) -> dict:
    guardrails = json.loads(GUARDRAILS_PATH.read_text())
    report = run_benchmark(entries=list(DEVELOPMENT_ENTRIES),
                           orders=tuple(guardrails["orders"]),
                           policies=tuple(guardrails["policies"]),
                           workers=workers, fresh=not resume, output_dir=output)
    report["summary"]["projected_official_seconds"] = (
        report["runtime_seconds"] * guardrails["heldout_worlds"] /
        guardrails["development_worlds"])
    per_worker = max((case.get("peak_rss_bytes", 0) for case in report["cases"]),
                     default=0)
    report["summary"]["peak_memory_bytes"] = int(per_worker * workers)
    report.pop("report_id")
    report["report_id"] = hashlib.sha256(_canonical(report).encode()).hexdigest()
    write_reports(output, report)

    proposal = {key: value for key, value in guardrails.items()
                if key.startswith(("min_", "max_"))}
    (output / "threshold_proposal.json").write_text(
        json.dumps(proposal, sort_keys=True, indent=2) + "\n")
    sealed = load_or_create_sealed_manifest(
        sealed_path, guardrails["heldout_worlds"])
    commitment = {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "manifest_sha256": hashlib.sha256(_canonical(sealed).encode()).hexdigest(),
        "world_count": len(sealed["entries"]),
        "orders": list(guardrails["orders"]),
    }
    (output / "heldout_manifest_commitment.json").write_text(
        json.dumps(commitment, sort_keys=True, indent=2) + "\n")
    write_inventory(output, extra_names=(
        "threshold_proposal.json", "heldout_manifest_commitment.json"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sealed-manifest", type=Path, default=DEFAULT_SEALED_PATH)
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse content-addressed development cases; accepted final runs omit this",
    )
    args = parser.parse_args()
    report = run_development(args.output, workers=args.workers,
                             sealed_path=args.sealed_manifest, resume=args.resume)
    print(json.dumps({"report_id": report["report_id"],
                      "cases": report["case_count"],
                      "runtime_seconds": report["runtime_seconds"],
                      "summary": report["summary"]}, sort_keys=True))


if __name__ == "__main__":
    main()
