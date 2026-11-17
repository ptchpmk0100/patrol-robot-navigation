"""Localization error (ticket 20), seam S7: run record + estimate log + map-frame offset in, errors and consistency out.
Expected values are worked out by hand from the geometry."""
import json, math, os
from pathlib import Path

import pytest

from patrol_eval import localization as L

EVO = Path(os.environ.get("PATROL_EVO_BIN_DIR", Path.home() / ".local/share/patrol-evo-venv/bin"))


def record(path, poses):
    lines = [{"type": "header", "schema": 1}]
    for i, (x, y) in enumerate(poses):
        lines.append({"type": "pose", "t": round(i * 0.1, 6), "poses": {"patrol_bot": [x, y, 0.15, 0.0, 0.0, 0.0, 1.0]}})
    Path(path).write_text("\n".join(json.dumps(l, separators=(",", ":")) for l in lines) + "\n")
    return path


def estimates(path, rows):
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def cov(xx, yy, xy=0.0):
    return [xx, xy, 0.0, xy, yy, 0.0, 0.0, 0.0, 0.01]


def test_nees_by_hand_diagonal_covariance(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(1.0, 0.0)] * 10), "patrol_bot")
    est = [{"t": 0.5, "x": 1.3, "y": 0.4, "yaw": 0.0, "cov": cov(0.25, 0.25), "odom": None}]       # e = (0.3, 0.4)
    c = L.consistency(truth, est)
    assert c["nees"]["mean"] == pytest.approx(0.09 / 0.25 + 0.16 / 0.25) and c["position_error_m"]["max"] == pytest.approx(0.5)


def test_nees_by_hand_correlated_covariance(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 10), "patrol_bot")
    est = [{"t": 0.5, "x": 1.0, "y": 1.0, "yaw": 0.0, "cov": cov(2.0, 2.0, 1.0), "odom": None}]    # P = [[2,1],[1,2]], e = (1,1)
    # P^-1 e = (1/3, 1/3), so e' P^-1 e = 2/3
    assert L.consistency(truth, est)["nees"]["mean"] == pytest.approx(2.0 / 3.0)


def test_map_offset_places_the_estimate_in_the_world(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(1.0, 0.0)] * 10), "patrol_bot")
    est = [{"t": 0.5, "x": -4.7, "y": -5.6, "yaw": 0.0, "cov": cov(0.25, 0.25), "odom": None}]
    assert L.consistency(truth, est, offset=(6.0, 6.0))["nees"]["mean"] == pytest.approx(1.0)
    assert L.consistency(truth, est)["position_error_m"]["max"] > 5


def test_share_outside_the_bounds(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 10), "patrol_bot")
    est = [{"t": 0.3, "x": 0.5, "y": 0.0, "yaw": 0.0, "cov": cov(0.25, 0.25), "odom": None},      # NEES 1.0: inside
           {"t": 0.5, "x": 3.0, "y": 0.0, "yaw": 0.0, "cov": cov(0.25, 0.25), "odom": None}]      # NEES 36: outside
    assert L.consistency(truth, est)["nees"]["share_outside"] == pytest.approx(0.5)


def test_nis_and_nees_report_the_shares_above_and_below_the_bounds(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 30), "patrol_bot")
    cv = cov(1.0, 1.0)
    rows = [{"t": 0.5 + 0.1 * i, "x": x, "y": 0.0, "yaw": 0.0, "cov": cv, "odom": [float(i), 0.0, 0.0]} for i, x in enumerate([0.0, 0.5, 3.0])]
    # NEES: e = 0, 0.5, 3.0 with P = 1: values 0, 0.25, 9 -> below 0.0506: 1 of 3, above 7.378: 1 of 3
    n = L.consistency(truth, rows)["nees"]
    assert n["share_below"] == pytest.approx(1 / 3) and n["share_above"] == pytest.approx(1 / 3) and n["share_outside"] == pytest.approx(2 / 3)


def test_estimates_without_a_matching_truth_row_are_skipped(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 5), "patrol_bot")       # truth covers t 0 to 0.4
    est = [{"t": 3.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "cov": cov(1, 1), "odom": None}]
    assert L.consistency(truth, est)["n"] == 0


def test_nis_by_hand(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 20), "patrol_bot")
    base = {"yaw": 0.0, "cov": cov(0.01, 0.01)}
    a = {"t": 0.5, "x": 0.0, "y": 0.0, "odom": [0.0, 0.0, 0.0], **base}
    # the odometry says 1 m forward; the estimate moved 1 m: innovation 0
    b = {"t": 0.6, "x": 1.0, "y": 0.0, "odom": [1.0, 0.0, 0.0], **base}
    assert L.consistency(truth, [a, b])["nis"]["mean"] == pytest.approx(0.0)
    # the estimate moved 1.2 m: v = (0.2, 0), S = 0.02 on the diagonal, NIS = 0.04 / 0.02 = 2
    b2 = {**b, "x": 1.2}
    assert L.consistency(truth, [a, b2])["nis"]["mean"] == pytest.approx(2.0)


def test_nis_uses_the_previous_heading_to_carry_the_odometry_increment(tmp_path):
    truth = L.read_truth(record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 20), "patrol_bot")
    cv = cov(0.01, 0.01)
    a = {"t": 0.5, "x": 0.0, "y": 0.0, "yaw": math.pi / 2, "cov": cv, "odom": [0.0, 0.0, math.pi / 2]}
    # odom frame rotated by 90 degrees: odom (0,1) is 1 m ahead of the robot; the map pose after moving ahead is (-1, 0)... heading is
    # +y in the map, so ahead is (0, 1) in the map
    b = {"t": 0.6, "x": 0.0, "y": 1.0, "yaw": math.pi / 2, "cov": cv, "odom": [0.0, 1.0, math.pi / 2]}
    assert L.consistency(truth, [a, b])["nis"]["mean"] == pytest.approx(0.0, abs=1e-9)


def test_report_without_estimates_says_so(tmp_path):
    r = record(tmp_path / "r.jsonl", [(0.0, 0.0)] * 5)
    e = estimates(tmp_path / "e.jsonl", [])
    assert L.report(r, "patrol_bot", e, (0, 0), tmp_path / "w", EVO)["error"] == "no estimate rows"


@pytest.mark.skipif(not (EVO / "evo_ape").exists(), reason="evo is not installed (see tools/check_localization.py)")
def test_evo_ate_and_rpe_on_a_constant_offset(tmp_path):
    n = 200
    truth = [(0.05 * i, 0.0) for i in range(n)]                      # 10 m straight line at 0.5 m/s
    r = record(tmp_path / "r.jsonl", truth)
    e = estimates(tmp_path / "e.jsonl", [{"t": round(i * 0.1, 6), "x": 0.05 * i + 0.1, "y": 0.0, "yaw": 0.0, "cov": cov(0.04, 0.04), "odom": None}
                                         for i in range(n)])
    rep = L.report(r, "patrol_bot", e, (0.0, 0.0), tmp_path / "w", EVO)
    assert rep["ate"]["rmse"] == pytest.approx(0.1, abs=1e-3)       # a constant 0.1 m offset in x
    assert rep["rpe"]["rmse"] == pytest.approx(0.0, abs=1e-3)       # the relative motion is exact
    assert (tmp_path / "w" / "gt.tum").exists() and (tmp_path / "w" / "est.tum").exists()
