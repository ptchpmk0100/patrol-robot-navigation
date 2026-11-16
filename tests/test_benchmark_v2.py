import hashlib
import json
from pathlib import Path

import numpy as np

from mobile_fusion.industrial.benchmark_v2 import summarize_cases, write_reports


def _case(policy: str, *, success: bool, failure: str = "none") -> dict:
    return {
        "seed": 1,
        "family": "parallel",
        "order": "bay_a",
        "policy": policy,
        "success": success,
        "contacts": 0,
        "clearance_m": 0.5 if policy == "baseline" else 0.7,
        "elapsed_s": 10.0,
        "path_m": 4.0,
        "coverage": 0.6,
        "map_iou": 0.5,
        "failure_category": failure,
    }


def test_paired_summary_discloses_total_and_successful_pair_counts():
    successful = [_case("baseline", success=True), _case("risk", success=True)]
    failed = [
        {**_case("baseline", success=True), "seed": 2},
        {**_case("risk", success=False, failure="no_route"), "seed": 2},
    ]

    summary = summarize_cases(successful + failed)

    assert summary["paired_total_count"] == 2
    assert summary["paired_success_count"] == 1
    assert summary["paired_failure_count"] == 1
    assert summary["failure_distribution"] == {"no_route": 1}
    assert np.isfinite(summary["median_time_ratio"])


def test_markdown_reports_reproducibility_samples_failures_and_runtime(tmp_path: Path):
    cases = [_case("baseline", success=True), _case("risk", success=True)]
    report = {
        "case_count": 2,
        "replay_count": 2,
        "runtime_seconds": 12.5,
        "source_commit": "a" * 40,
        "source_dirty": True,
        "source_diff_sha256": "b" * 64,
        "summary": summarize_cases(cases),
        "cases": cases,
    }

    write_reports(tmp_path, report)

    markdown = (tmp_path / "report.md").read_text()
    assert "12.500" in markdown
    assert "1 / 1" in markdown
    assert "Dirty worktree: yes" in markdown
    assert "Failure distribution" in markdown
    assert (tmp_path / "SHA256SUMS").is_file()
    entries = (tmp_path / "SHA256SUMS").read_text().splitlines()
    assert any(line.endswith("  cases.csv") for line in entries)
    expected = hashlib.sha256((tmp_path / "cases.csv").read_bytes()).hexdigest()
    assert f"{expected}  cases.csv" in entries

