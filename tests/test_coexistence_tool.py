"""Ticket 19 measurement helpers (no Project A, no simulation)."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "coexistence", Path(__file__).resolve().parents[1] / "tools" / "coexistence.py")
coexistence = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(coexistence)


def test_reads_project_a_headless_fps_lines_only():
    text = ("record mode: cubes from seed 3\n"
            "   29.8 FPS | hand detected  97% | engaged\n"
            "  30.1 FPS | hand detected 100% | released | HAND LOST\n"
            "1800 frames in 60.0 s = 30.0 FPS; hand detected in 98% of frames\n")
    assert coexistence.fps_values(text) == [29.8, 30.1]


def test_parses_kernel_cpu_lists():
    assert coexistence.parse_cpu_list("8-11") == {8, 9, 10, 11}
    assert coexistence.parse_cpu_list("0,2,4-5") == {0, 2, 4, 5}
