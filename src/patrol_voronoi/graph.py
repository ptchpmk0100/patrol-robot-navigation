"""Generalized Voronoi graph (medial axis) of a saved occupancy map.

free (bool, row 0 = top as in a PGM, True = free) -> distance to the nearest obstacle -> cells the robot centre may use (distance >= robot radius)
-> topology-preserving skeleton of that region -> pixel graph -> contracted graph whose edges carry their polyline, length and clearance.
Nothing here reads the simulator: the input is the map file and the robot radius, as for any saved-map planner.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

SQ2 = math.sqrt(2.0)
_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def load_map_yaml(yaml_path):
    """Read a Nav2 map (yaml + pgm). Returns (free bool array row 0 = top, resolution, origin_x, origin_y)."""
    meta = {}
    for line in Path(yaml_path).read_text().splitlines():
        if ":" in line and not line.strip().startswith("#"):
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    res = float(meta["resolution"])
    ox, oy = [float(t) for t in meta["origin"].strip("[]").split(",")[:2]]
    img = _read_pgm(Path(yaml_path).parent / meta["image"].strip("'\""))
    negate = int(meta.get("negate", 0))
    occ = img / 255.0 if negate else (255.0 - img) / 255.0       # map_server: occupancy probability = (255 - pixel) / 255 unless negate
    free = occ < float(meta.get("free_thresh", 0.25))
    return free, res, ox, oy


def _read_pgm(path):
    data = Path(path).read_bytes()
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    i += 1
    if tokens[0] != b"P5":
        raise ValueError(f"{path}: only binary PGM (P5) is supported")
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data, dtype=np.uint8, count=w * h, offset=i).reshape(h, w).astype(np.float64)


@dataclass
class VoronoiGraph:
    resolution: float
    origin: tuple              # world position of the lower-left corner of the map
    shape: tuple               # (rows, cols)
    robot_radius: float
    clearance: np.ndarray      # metres to the nearest obstacle, per cell (row 0 = top)
    region: np.ndarray         # cells the robot centre may occupy
    pixels: nx.Graph           # skeleton pixel graph, node = (row, col), edge weight = step length in metres
    nodes: dict = field(default_factory=dict)      # id -> {"x","y","clearance","degree"}
    edges: list = field(default_factory=list)      # {"a","b","points" [[x,y]..],"length_m","clearance_min","clearance_mean"}

    def to_world(self, rc):
        r, c = rc
        return (self.origin[0] + (c + 0.5) * self.resolution, self.origin[1] + (self.shape[0] - 1 - r + 0.5) * self.resolution)

    def to_cell(self, x, y):
        c = int(math.floor((x - self.origin[0]) / self.resolution))
        r = self.shape[0] - 1 - int(math.floor((y - self.origin[1]) / self.resolution))
        return r, c

    def to_json(self):
        return {"schema": 1, "resolution": self.resolution, "origin": list(self.origin), "robot_radius": self.robot_radius,
                "nodes": self.nodes, "edges": self.edges}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_json()) + "\n")

    def components(self):
        return [sorted(c) for c in nx.connected_components(self.pixels)]


def _step(a, b):
    return SQ2 if (a[0] != b[0] and a[1] != b[1]) else 1.0


def _pixel_graph(skel):
    g = nx.Graph()
    rs, cs = np.nonzero(skel)
    pts = set(zip(rs.tolist(), cs.tolist()))
    for p in pts:
        g.add_node(p)
    for (r, c) in pts:
        for dr, dc in _NEIGH:
            q = (r + dr, c + dc)
            if q in pts and q > (r, c):
                if dr != 0 and dc != 0 and ((r + dr, c) in pts or (r, c + dc) in pts):
                    continue            # a corner step next to an orthogonal neighbour would only make triangles
                g.add_edge((r, c), q, weight=_step((r, c), q))
    return g


def _prune_spurs(g, dist, prune_cells):
    """Remove leaf branches (a chain from a leaf to the first junction) shorter than prune_cells, as long as a junction exists at their end."""
    changed = True
    while changed:
        changed = False
        for leaf in [n for n in g.nodes if g.degree(n) == 1]:
            if leaf not in g:
                continue
            chain, prev, cur = [leaf], None, leaf
            while True:
                nxt = [m for m in g.neighbors(cur) if m != prev]
                if not nxt:
                    chain = None                      # an isolated path: nothing to prune against
                    break
                prev, cur = cur, nxt[0]
                if g.degree(cur) != 2:
                    break
                chain.append(cur)
            if chain is None or g.degree(cur) < 3:
                continue
            length = sum(_step(a, b) for a, b in zip(chain, chain[1:] + [cur]))
            if length < prune_cells:
                g.remove_nodes_from(chain)
                changed = True
    return g


def build_graph(free, resolution, origin, robot_radius, prune_m=0.8):
    """Build the graph; `origin` is the world position of the lower-left corner. Cells beyond the map border count as obstacles."""
    free = np.asarray(free, dtype=bool)
    padded = np.pad(free, 1, constant_values=False)
    dist = (ndimage.distance_transform_edt(padded)[1:-1, 1:-1]) * resolution
    region = free & (dist >= robot_radius - 1e-9)
    skel = skeletonize(region)
    labels, n = ndimage.label(region, structure=np.ones((3, 3)))
    for comp in range(1, n + 1):                           # a small region the thinning dropped completely keeps its widest cell
        mask = labels == comp
        if not skel[mask].any():
            rr, cc = np.nonzero(mask)
            k = int(np.argmax(dist[rr, cc]))
            skel[rr[k], cc[k]] = True
    pix = _pixel_graph(skel)
    _prune_spurs(pix, dist, prune_m / resolution)
    g = VoronoiGraph(resolution, tuple(origin), free.shape, robot_radius, dist, region, pix)
    _contract(g)
    return g


def _contract(g):
    pix = g.pixels
    keys = {n for n in pix.nodes if pix.degree(n) != 2}
    seen_cycle_nodes = set()
    for comp in nx.connected_components(pix):              # a loop without any junction: pick one pixel to start from
        if not (comp & keys):
            keys.add(min(comp))
    ids = {n: i for i, n in enumerate(sorted(keys))}
    for n, i in ids.items():
        x, y = g.to_world(n)
        g.nodes[str(i)] = {"x": round(x, 4), "y": round(y, 4), "clearance": round(float(g.clearance[n]), 4), "degree": pix.degree(n)}
    done = set()
    for start in sorted(keys):
        for nb in pix.neighbors(start):
            if (start, nb) in done:
                continue
            chain, prev, cur = [start, nb], start, nb
            while cur not in keys:
                nxt = [m for m in pix.neighbors(cur) if m != prev]
                prev, cur = cur, nxt[0]
                chain.append(cur)
            done.add((start, chain[1]))
            done.add((cur, chain[-2]))
            length = sum(_step(a, b) for a, b in zip(chain, chain[1:])) * g.resolution
            cl = [float(g.clearance[p]) for p in chain]
            g.edges.append({"a": ids[start], "b": ids[cur], "points": [[round(v, 4) for v in g.to_world(p)] for p in chain],
                            "length_m": round(length, 4), "clearance_min": round(min(cl), 4), "clearance_mean": round(sum(cl) / len(cl), 4)})
    # an isolated single pixel has no edge: it is a node only
