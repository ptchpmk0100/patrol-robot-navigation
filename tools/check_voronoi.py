#!/usr/bin/env python3
"""check-voronoi (ticket 33): the Voronoi graph builder on the text test maps (tests/test_voronoi.py) and on generated worlds.

For each generated world (seeds 100 to 109 by default) the graph is built from the world's own map.yaml with the robot's inscribed radius, and
checked against independent computations: (1) connectivity: the skeleton has exactly one connected piece for every connected piece of the
usable free space (flood fill), so it is never disconnected where the space is connected; (2) every edge's clearance equals the minimum, over its
cells, of the distance to the nearest obstacle cell computed with a KD-tree (a different algorithm from the builder's distance transform);
(3) every edge cell lies where the robot fits; (4) the mission's checkpoints and dock are routable exactly when they are connected in the free space.
Exit 0 only if the unit tests and all of these pass. Output: outputs/voronoi/<time>/summary.json (+ one graph json per world).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_voronoi import build_graph, load_map_yaml, plan_legs  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402

ROBOT_RADIUS = 0.39            # the robot's inscribed radius: half of the 0.78 m width
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="100,101,102,103,104,105,106,107,108,109")
ap.add_argument("--skip-unit-tests", action="store_true")
args = ap.parse_args()
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg, flush=True)


if not args.skip_unit_tests:
    import pytest
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / "tests" / "test_voronoi.py")])
    if code != 0:
        fail(f"tests/test_voronoi.py exited {int(code)}")
out = ROOT / "outputs" / "voronoi" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
summary = {}
for seed in [int(s) for s in args.seeds.split(",")]:
    d = g.write_world(g.generate(seed), out / "worlds")
    spec = json.loads((d / "mission.json").read_text())
    free, res, ox, oy = load_map_yaml(d / "map.yaml")
    G = build_graph(free, res, (ox, oy), ROBOT_RADIUS)
    G.save(out / f"graph_s{seed}.json")
    # (1) connectivity against a flood fill of the usable space
    region_labels, n_region = ndimage.label(G.region, structure=np.ones((3, 3)))
    pieces = G.components()
    per_piece = {int(region_labels[c[0]]) for c in pieces}
    if any(len({int(region_labels[p]) for p in c}) != 1 for c in pieces):
        fail(f"seed {seed}: a skeleton piece spans two separate pieces of free space")
    if len(pieces) != n_region or per_piece != set(range(1, n_region + 1)):
        fail(f"seed {seed}: the free space has {n_region} connected pieces but the skeleton has {len(pieces)} (pieces without skeleton: "
             f"{sorted(set(range(1, n_region + 1)) - per_piece)})")
    # (2) and (3) edge clearance against a KD-tree of obstacle cells
    obst = np.argwhere(~np.pad(free, 1, constant_values=False))
    tree = cKDTree(obst)
    worst = 0.0
    for e in G.edges:
        cells = np.array([G.to_cell(x, y) for x, y in e["points"]]) + 1
        dmin = float(tree.query(cells)[0].min() * res)
        worst = max(worst, abs(dmin - e["clearance_min"]))
        if abs(dmin - e["clearance_min"]) > 1e-3:
            fail(f"seed {seed}: an edge states clearance {e['clearance_min']} m but the KD-tree gives {dmin:.4f} m")
        if e["clearance_min"] < ROBOT_RADIUS - 1e-3:
            fail(f"seed {seed}: an edge has clearance {e['clearance_min']} m, less than the robot radius {ROBOT_RADIUS}")
    # (4) checkpoints and dock routable exactly when connected in the free space
    stops = [(c["id"], c["position"]) for c in spec["checkpoints"]] + [("dock", spec["dock"]["position"])]
    start = spec["start_pose"][:2]
    start_lab = int(region_labels[G.to_cell(*start)]) if G.region[G.to_cell(*start)] else None
    legs = plan_legs(G, start, stops)
    prev = start
    for (sid, xy), leg in zip(stops, legs):
        cell = G.to_cell(*xy)
        lab = int(region_labels[cell]) if G.region[cell] else None
        here_lab = int(region_labels[G.to_cell(*prev)]) if G.region[G.to_cell(*prev)] else None
        connected = lab is not None and lab == here_lab
        if connected == bool(leg.get("unreachable")):
            fail(f"seed {seed}: leg to {sid} is {'unreachable' if leg.get('unreachable') else 'routed'} but the free space says "
                 f"{'connected' if connected else 'not connected'}")
        if not leg.get("unreachable"):
            prev = xy
    summary[str(seed)] = {"nodes": len(G.nodes), "edges": len(G.edges), "pieces": len(pieces), "free_pieces": int(n_region),
                          "max_clearance_error_m": round(worst, 6), "legs": [{k: v for k, v in l.items() if k != "path"} for l in legs]}
    print(f"seed {seed}: {len(G.nodes)} nodes, {len(G.edges)} edges, {len(pieces)} piece(s) for {n_region} free piece(s), "
          f"max clearance error {worst:.1e} m, legs {[l.get('clearance_min', 'unreachable') for l in legs]}", flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-voronoi: folder {out}")
if fails:
    print(f"check-voronoi: {len(fails)} failure(s)")
    sys.exit(1)
print("check-voronoi: ok")
