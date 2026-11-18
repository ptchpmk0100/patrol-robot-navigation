"""Overlay drawing for the demo video (ticket F2d): pinhole projection of world points into a Gazebo camera image, and the layers drawn
on a frame. Expected values are worked out by hand from the camera geometry."""
import math

import numpy as np
import pytest

from patrol_worlds.overlay import Camera


def test_a_point_straight_ahead_of_the_camera_is_in_the_image_centre():
    cam = Camera((0.0, 0.0, 2.0, 0.0, 0.0, 0.0), hfov=1.2, size=(640, 360))      # looking along +x, level
    (u, v, depth), = cam.project(np.array([[5.0, 0.0, 2.0]]))
    assert (u, v) == pytest.approx((320.0, 180.0)) and depth == pytest.approx(5.0)


def test_left_is_left_and_up_is_up():
    cam = Camera((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), hfov=1.2, size=(640, 360))
    (u, v, _), = cam.project(np.array([[4.0, 1.0, 0.5]]))                        # +y is the camera's left, +z up
    assert u < 320 and v < 180
    f = 320 / math.tan(0.6)
    assert u == pytest.approx(320 - f * 1.0 / 4.0) and v == pytest.approx(180 - f * 0.5 / 4.0)


def test_a_positive_pitch_looks_down():
    cam = Camera((0.0, 0.0, 3.0, 0.0, math.atan2(3.0, 4.0), 0.0), hfov=1.2, size=(640, 360))
    (u, v, _), = cam.project(np.array([[4.0, 0.0, 0.0]]))                         # the floor point the optical axis hits
    assert (u, v) == pytest.approx((320.0, 180.0), abs=1e-6)


def test_yaw_turns_the_camera_to_the_left():
    cam = Camera((0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2), hfov=1.2, size=(640, 360))   # looking along +y
    (u, v, d), = cam.project(np.array([[0.0, 5.0, 0.0]]))
    assert (u, v, d) == pytest.approx((320.0, 180.0, 5.0))
    (u2, _, _), = cam.project(np.array([[-1.0, 5.0, 0.0]]))                           # -x is to the left of a camera that looks along +y
    assert u2 < 320


def test_points_behind_the_camera_have_no_pixel():
    cam = Camera((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), hfov=1.2, size=(640, 360))
    (u, v, d), = cam.project(np.array([[-1.0, 0.0, 0.0]]))
    assert d < 0 and math.isnan(u) and math.isnan(v)


# ---- the layers drawn on a frame
from PIL import Image

from patrol_worlds.overlay import checkpoint_states, draw_overlay, robot_yaw, status_line

CPS = [{"id": "cp1", "position": [4.0, 0.0], "radius": 0.5}, {"id": "cp2", "position": [8.0, 0.0], "radius": 0.5}]
DOCK = {"position": [0.0, 0.0], "radius": 0.5}


def track(points):
    """(t, x, y) samples one per second."""
    return [(float(i), x, y) for i, (x, y) in enumerate(points)]


def test_robot_yaw_from_a_quaternion():
    s = math.sin(math.pi / 4)
    assert robot_yaw([0.0, 0.0, s, math.cos(math.pi / 4)]) == pytest.approx(math.pi / 2)


def test_checkpoints_are_visited_in_order_and_the_goal_moves_on():
    path = track([(0, 0), (2, 0), (4, 0), (4, 0), (6, 0), (8, 0), (8, 0), (4, 0), (0, 0)])
    st = checkpoint_states(path, CPS, DOCK, t=1.0, inspect_s=0.0)
    assert [c["state"] for c in st["checkpoints"]] == ["current", "pending"] and st["dock"] == "pending" and st["goal"] == "cp1"
    st = checkpoint_states(path, CPS, DOCK, t=3.0, inspect_s=0.0)
    assert [c["state"] for c in st["checkpoints"]] == ["done", "current"] and st["goal"] == "cp2"
    st = checkpoint_states(path, CPS, DOCK, t=6.5, inspect_s=0.0)
    assert [c["state"] for c in st["checkpoints"]] == ["done", "done"] and st["dock"] == "current" and st["goal"] == "dock"
    st = checkpoint_states(path, CPS, DOCK, t=8.0, inspect_s=0.0)
    assert st["dock"] == "done" and st["goal"] is None


def test_a_checkpoint_is_inspected_for_inspect_s_after_the_robot_arrives():
    path = track([(0, 0), (2, 0), (4, 0), (4, 0), (4, 0), (4, 0), (6, 0)])        # arrives at t = 2 s
    st = checkpoint_states(path, CPS, DOCK, t=3.0, inspect_s=2.0)
    assert st["checkpoints"][0]["state"] == "current" and st["inspecting"] is True and st["goal"] == "cp1"
    st = checkpoint_states(path, CPS, DOCK, t=4.5, inspect_s=2.0)
    assert st["checkpoints"][0]["state"] == "done" and st["inspecting"] is False and st["goal"] == "cp2"


def test_a_checkpoint_passed_out_of_order_does_not_count():
    path = track([(0, 0), (8, 0), (8, 0)])                 # cp2 reached while cp1 is still open
    st = checkpoint_states(path, CPS, DOCK, t=2.0, inspect_s=0.0)
    assert [c["state"] for c in st["checkpoints"]] == ["current", "pending"]


def test_the_status_line_says_what_the_robot_is_doing():
    base = {"goal": "cp2", "inspecting": False, "dock": "pending"}
    assert status_line({**base}) == "Driving to checkpoint 2"
    assert status_line({**base, "inspecting": True}) == "Inspecting checkpoint 2"
    assert status_line({"goal": "dock", "inspecting": False, "dock": "current"}) == "Returning to the dock"
    assert status_line({"goal": None, "inspecting": False, "dock": "done"}) == "Patrol complete"


def _scene(**over):
    cam = Camera((0.0, -20.0, 15.0, 0.0, 0.72, math.pi / 2), hfov=1.5, size=(640, 360))
    base = {"robot": (0.0, 0.0, 0.0), "scan": None, "plan": None, "trail": None, "checkpoints": [], "dock": None, "hud": None}
    base.update(over)
    return cam, base


def _px(img, uv):
    return img.getpixel((int(round(uv[0])), int(round(uv[1]))))


def test_the_planned_path_is_drawn_where_the_world_path_projects():
    cam, scene = _scene(plan=np.array([[-3.0, 0.0], [3.0, 0.0]]))
    img = draw_overlay(Image.new("RGBA", (640, 360), (60, 60, 60, 255)), cam, scene)
    u, v, _ = cam.project(np.array([[0.0, 0.0, 0.05]]))[0]
    r, g, b, _ = _px(img, (u, v))
    assert b > 150 and g > 120 and r < 100                  # cyan on grey


def test_a_scan_beam_is_a_green_line_to_the_hit_point():
    ranges = np.full(360, -1.0)
    ranges[0] = 3.0                                         # one hit straight ahead (angle 0, robot yaw 0) at 3 m
    cam, scene = _scene(scan={"a0": 0.0, "da": 2 * math.pi / 360, "ranges": ranges})
    img = draw_overlay(Image.new("RGBA", (640, 360), (60, 60, 60, 255)), cam, scene)
    u, v, _ = cam.project(np.array([[3.0, 0.0, 0.35]]))[0]
    around = [img.getpixel((int(u) + dx, int(v) + dy)) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]
    assert any(g > 150 and r < 230 and b < 200 for r, g, b, _ in around)
    mid = cam.project(np.array([[1.5, 0.0, 0.35]]))[0]
    assert any(img.getpixel((int(mid[0]) + dx, int(mid[1]) + dy))[1] > 75 for dx in (-1, 0, 1) for dy in (-1, 0, 1))      # the ray itself


def test_a_current_checkpoint_ring_is_orange_and_a_done_one_green():
    cps = [{"id": "cp1", "position": [-4.0, 0.0], "radius": 0.5, "state": "done"}, {"id": "cp2", "position": [4.0, 0.0], "radius": 0.5, "state": "current"}]
    cam, scene = _scene(checkpoints=cps)
    img = draw_overlay(Image.new("RGBA", (640, 360), (60, 60, 60, 255)), cam, scene)
    ring = lambda c: cam.project(np.array([[c[0] + 0.5, c[1], 0.03]]))[0]      # noqa: E731
    done, cur = _px(img, ring(cps[0]["position"])), _px(img, ring(cps[1]["position"]))
    assert done[1] > done[0] and done[1] > 150                # green
    assert cur[0] > 200 and cur[2] < 120                      # orange / amber


def test_the_hud_panel_darkens_the_corner_and_nothing_else():
    cam, scene = _scene(hud={"title": "Autonomous patrol", "lines": ["Driving to checkpoint 2"]})
    base = Image.new("RGBA", (640, 360), (200, 200, 200, 255))
    img = draw_overlay(base, cam, scene)
    assert _px(img, (30, 30))[0] < 120 and _px(img, (600, 340)) == (200, 200, 200, 255)


def test_the_hud_can_sit_in_the_bottom_left_corner():
    cam, scene = _scene(hud={"title": "Autonomous patrol", "lines": ["Driving to checkpoint 2"], "anchor": "bottom-left"})
    img = draw_overlay(Image.new("RGBA", (640, 360), (200, 200, 200, 255)), cam, scene)
    assert _px(img, (30, 340))[0] < 120 and _px(img, (30, 20)) == (200, 200, 200, 255)


def test_a_halo_ring_marks_the_robot():
    cam, scene = _scene(halo=True)
    img = draw_overlay(Image.new("RGBA", (640, 360), (60, 60, 60, 255)), cam, scene)
    r, g, b, _ = _px(img, cam.project(np.array([[0.95, 0.0, 0.05]]))[0])
    assert r > 200 and b > 150 and g < 140                                    # magenta
