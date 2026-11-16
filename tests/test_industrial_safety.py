"""Physical safety evidence must be sampled at every MuJoCo substep."""

import mujoco
import numpy as np

from mobile_fusion.industrial.world import IndustrialWorld


FORBIDDEN_PREFIXES = ("rack_", "pallet_", "wall_", "conveyor_")


def _names(model) -> list[str]:
    return [model.geom(i).name or "" for i in range(model.ngeom)]


def test_prohibited_contacts_match_an_independent_per_substep_count():
    world = IndustrialWorld(seed=73, scenario="normal")
    names = _names(world.model)
    amr = np.array([name.startswith("amr_") for name in names])
    forbidden = np.array([name.startswith(FORBIDDEN_PREFIXES) or name == "traffic_body"
                          for name in names])
    reference = {"count": 0, "substeps": 0}

    def count_every_substep(model, data) -> None:
        # mjcb_control runs inside each mj_step substep, after collision detection.
        reference["substeps"] += 1
        if data.ncon:
            pairs = data.contact.geom[:data.ncon]
            hits = (amr[pairs[:, 0]] & forbidden[pairs[:, 1]]) | (
                amr[pairs[:, 1]] & forbidden[pairs[:, 0]])
            reference["count"] += int(np.count_nonzero(hits))

    mujoco.set_mjcb_control(count_every_substep)
    try:
        # Straight from the depot into the far conveyor: first contact near tick 206.
        for _ in range(230):
            world.step(left=6.0, right=6.0, station_action=0, seconds=0.1)
    finally:
        mujoco.set_mjcb_control(None)

    assert reference["substeps"] == 230 * 50
    assert reference["count"] > 0
    assert world.prohibited_contact_count == reference["count"]


def test_clearance_is_a_surface_distance_that_reaches_zero_only_at_contact():
    world = IndustrialWorld(seed=73, scenario="normal")
    clearances = []
    for _ in range(230):
        before = world.prohibited_contact_count
        world.step(left=6.0, right=6.0, station_action=0, seconds=0.1)
        clearances.append((before, world.prohibited_contact_count,
                           world.min_true_clearance))
    contact_free = [value for before, after, value in clearances if after == 0]
    assert len(contact_free) > 150
    # A circle-minus-box proxy goes negative here while the chassis is still clear.
    assert min(contact_free) >= 0.0
    assert world.prohibited_contact_count > 0
    assert world.min_true_clearance <= 0.01
