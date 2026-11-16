"""17F runner guards; no simulation and no access to the real sealed manifest."""

import json

import pytest

from mobile_fusion.industrial import heldout_v2


def test_a_previous_attempt_blocks_a_second_run(tmp_path):
    marker = tmp_path / "attempted"
    marker.write_text("{}")
    with pytest.raises(RuntimeError, match="runs once"):
        heldout_v2.preflight(sealed_path=tmp_path / "sealed.json", marker=marker,
                             output=tmp_path / "out")


def test_existing_evidence_blocks_a_second_run(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "report.json").write_text("{}")
    with pytest.raises(RuntimeError, match="runs once"):
        heldout_v2.preflight(sealed_path=tmp_path / "sealed.json",
                             marker=tmp_path / "attempted", output=tmp_path / "out")


def test_a_missing_sealed_manifest_is_never_recreated(tmp_path, monkeypatch):
    monkeypatch.setattr(heldout_v2, "_git", lambda *args: type(
        "Done", (), {"stdout": "", "returncode": 0})())
    monkeypatch.setattr(heldout_v2, "frozen_source_commit", lambda: "abc")
    sealed = tmp_path / "sealed.json"
    with pytest.raises(RuntimeError, match="missing"):
        heldout_v2.preflight(sealed_path=sealed, marker=tmp_path / "attempted",
                             output=tmp_path / "out")
    assert not sealed.exists()


def test_run_marks_the_attempt_before_simulating_and_binds_the_manifest(tmp_path, monkeypatch):
    marker = tmp_path / "attempted"
    seen = {}
    sealed = {"entries": [{"seed": 1, "family": "parallel"}], "orders": ["bay_a", "bay_c"]}
    monkeypatch.setattr(heldout_v2, "preflight", lambda **kwargs: (sealed, "d" * 64))
    monkeypatch.setattr(heldout_v2, "frozen_source_commit", lambda: "f" * 40)

    def fake_benchmark(**kwargs):
        seen["marker_existed"] = marker.exists()
        seen["fresh"] = kwargs["fresh"]
        return {"report_id": "x", "case_count": 0, "runtime_seconds": 0.0, "summary": {}}

    monkeypatch.setattr(heldout_v2, "run_benchmark", fake_benchmark)
    monkeypatch.setattr(heldout_v2, "write_reports", lambda output, report: None)
    report = heldout_v2.run_heldout(output=tmp_path / "out", workers=4,
                                    sealed_path=tmp_path / "sealed.json", marker=marker)

    assert seen == {"marker_existed": True, "fresh": True}
    assert report["sealed_manifest_sha256"] == "d" * 64
    assert report["frozen_source_commit"] == "f" * 40
    assert json.loads(marker.read_text())["sealed_manifest_sha256"] == "d" * 64
