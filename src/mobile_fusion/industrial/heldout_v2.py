"""Ticket 17F: execute the sealed 20-world held-out matrix exactly once."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from mobile_fusion.industrial.benchmark_v2 import run_benchmark, write_reports
from mobile_fusion.industrial.development_v2 import (
    DEFAULT_SEALED_PATH,
    GUARDRAILS_PATH,
    ROOT,
    _canonical,
    load_or_create_sealed_manifest,
)


DEVELOPMENT_REPORT = ROOT / "outputs" / "generated_benchmark" / "development" / "report.json"
COMMITMENT = (ROOT / "outputs" / "generated_benchmark" / "development" /
              "heldout_manifest_commitment.json")
DEFAULT_OUTPUT = ROOT / "outputs" / "generated_benchmark" / "heldout"
DEFAULT_MARKER = ROOT / ".sealed" / "heldout-v2.attempted"
# Everything that decides navigation, physics or scoring; frozen at 17E.
STACK_PATHS = (
    "src/mobile_fusion/industrial/control_v2.py",
    "src/mobile_fusion/industrial/planning_v2.py",
    "src/mobile_fusion/industrial/generated_mission.py",
    "src/mobile_fusion/industrial/generated.py",
    "src/mobile_fusion/industrial/mission.py",
    "src/mobile_fusion/industrial/mapping.py",
    "src/mobile_fusion/industrial/world.py",
    "src/mobile_fusion/industrial/failures.py",
    "src/mobile_fusion/industrial/benchmark_v2.py",
    "acceptance/generated_guardrails.json",
)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def frozen_source_commit() -> str:
    """The development-evidence source commit approved at 17E."""
    return str(json.loads(DEVELOPMENT_REPORT.read_text())["source_commit"])


def preflight(*, sealed_path: Path, marker: Path, output: Path) -> tuple[dict, str]:
    """Refuse every condition that would waste or invalidate the single run."""
    if marker.exists():
        raise RuntimeError(f"held-out v2 was already attempted ({marker}); it runs once")
    if (output / "report.json").exists():
        raise RuntimeError("held-out v2 evidence already exists; it runs once")
    if _git("status", "--porcelain", "--", "src", "acceptance", "tests").stdout.strip():
        raise RuntimeError("commit all code first: a dirty tree cannot pass the gate")
    frozen = frozen_source_commit()
    if _git("diff", "--quiet", frozen, "HEAD", "--", *STACK_PATHS).returncode != 0:
        raise RuntimeError(f"navigation stack differs from the 17E-frozen source {frozen}")
    if not sealed_path.is_file():
        raise RuntimeError("sealed manifest is missing; it must never be recreated here")
    guardrails = json.loads(GUARDRAILS_PATH.read_text())
    sealed = load_or_create_sealed_manifest(sealed_path, guardrails["heldout_worlds"])
    digest = hashlib.sha256(_canonical(sealed).encode()).hexdigest()
    if digest != json.loads(COMMITMENT.read_text())["manifest_sha256"]:
        raise RuntimeError("sealed manifest does not match the published commitment")
    return sealed, digest


def run_heldout(*, output: Path, workers: int, sealed_path: Path, marker: Path) -> dict:
    sealed, digest = preflight(sealed_path=sealed_path, marker=marker, output=output)
    guardrails = json.loads(GUARDRAILS_PATH.read_text())
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(json.dumps({"sealed_manifest_sha256": digest,
                                 "head": _git("rev-parse", "HEAD").stdout.strip()}) + "\n")
    report = run_benchmark(entries=list(sealed["entries"]), orders=tuple(sealed["orders"]),
                           policies=tuple(guardrails["policies"]), workers=workers,
                           fresh=True, output_dir=output)
    report["sealed_manifest_sha256"] = digest
    report["frozen_source_commit"] = frozen_source_commit()
    report.pop("report_id")
    report["report_id"] = hashlib.sha256(_canonical(report).encode()).hexdigest()
    write_reports(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sealed-manifest", type=Path, default=DEFAULT_SEALED_PATH)
    parser.add_argument("--marker", type=Path, default=DEFAULT_MARKER)
    parser.add_argument("--preflight-only", action="store_true",
                        help="check every precondition without running anything")
    args = parser.parse_args()
    if args.preflight_only:
        _, digest = preflight(sealed_path=args.sealed_manifest, marker=args.marker,
                              output=args.output)
        print(json.dumps({"preflight": "ok", "sealed_manifest_sha256": digest}))
        return
    report = run_heldout(output=args.output, workers=args.workers,
                         sealed_path=args.sealed_manifest, marker=args.marker)
    print(json.dumps({"report_id": report["report_id"], "cases": report["case_count"],
                      "runtime_seconds": report["runtime_seconds"],
                      "summary": report["summary"]}, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
