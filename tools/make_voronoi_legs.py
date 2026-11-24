#!/usr/bin/env python3
"""Voronoi patrol planner, offline step (ticket 34): saved map + mission in, the legs of the patrol out.

Builds the generalized Voronoi graph of the saved map (patrol_voronoi), routes start -> checkpoint 1 -> ... -> dock along it with a clearance-aware
cost and writes route_legs.json: per leg the via points (about every 1.5 m) that the mission runner passes to Nav2 as NavigateThroughPoses poses.
Runs with the project's python (scipy, scikit-image, networkx); the ROS side only reads the JSON.
usage: make_voronoi_legs.py --map MAP.yaml --mission MISSION.json --out route_legs.json [--robot-radius 0.39] [--spacing 1.5]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_voronoi import build_graph, load_map_yaml, plan_legs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--map", required=True)
ap.add_argument("--mission", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--robot-radius", type=float, default=0.39)
ap.add_argument("--spacing", type=float, default=1.5)
args = ap.parse_args()
spec = json.loads(Path(args.mission).read_text())
free, res, ox, oy = load_map_yaml(args.map)
graph = build_graph(free, res, (ox, oy), args.robot_radius)
stops = [(c["id"], c["position"]) for c in spec["checkpoints"]] + [("dock", spec["dock"]["position"])]
legs = plan_legs(graph, spec["start_pose"][:2], stops, args.spacing)
Path(args.out).write_text(json.dumps({"schema": 1, "planner": "voronoi", "robot_radius": args.robot_radius, "spacing_m": args.spacing,
                                      "nodes": len(graph.nodes), "edges": len(graph.edges), "legs": legs}, indent=1) + "\n")
print(f"{len(legs)} legs, {sum(1 for l in legs if l.get('unreachable'))} unreachable, graph {len(graph.nodes)} nodes {len(graph.edges)} edges")
