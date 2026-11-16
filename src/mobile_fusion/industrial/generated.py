"""Deterministic generated warehouse specifications and feasibility checks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np


GENERATOR_VERSION = "warehouse-v2"
FAMILIES = ("parallel", "cross", "islands")
BOUNDS = (-8.0, -5.0, 8.0, 5.0)
STATIONS = {
    "depot": (-7.0, -4.0),
    "pickup": (-7.0, -1.85),
    "bay_a": (6.15, -3.0),
    "bay_b": (6.15, 0.0),
    "bay_c": (6.15, 3.0),
}


@dataclass(frozen=True)
class ObstacleSpec:
    identity: str
    bounds: tuple[float, float, float, float]
    kind: str = "rack"

    def to_dict(self) -> dict:
        return {"id": self.identity, "bounds": list(self.bounds), "kind": self.kind}


@dataclass(frozen=True)
class WarehouseSpec:
    seed: int
    family: str
    obstacles: tuple[ObstacleSpec, ...]
    version: str = GENERATOR_VERSION
    bounds: tuple[float, float, float, float] = BOUNDS

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "seed": self.seed,
            "family": self.family,
            "bounds": list(self.bounds),
            "obstacles": [obstacle.to_dict() for obstacle in self.obstacles],
            "stations": {name: list(point) for name, point in STATIONS.items()},
        }

    @property
    def identity(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                             allow_nan=False)
        return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class FeasibilityReport:
    feasible: bool
    orders: tuple[str, ...]
    min_clearance_m: float
    reachable_stations: tuple[str, ...]


class GeneratedIndustrialWorld:
    """Construct the physical adapter without exposing it to the navigator."""

    def __new__(cls, spec: WarehouseSpec):
        from mobile_fusion.industrial.world import IndustrialWorld

        return IndustrialWorld(seed=spec.seed, scenario="generated", layout=spec)


def _obstacle(identity: str, center: tuple[float, float],
              size: tuple[float, float], *, kind: str = "rack") -> ObstacleSpec:
    x, y = center
    half_x, half_y = size
    return ObstacleSpec(identity, (round(x - half_x, 3), round(y - half_y, 3),
                                   round(x + half_x, 3), round(y + half_y, 3)), kind)


def _parallel(rng: np.random.Generator) -> list[ObstacleSpec]:
    obstacles = []
    for index, y in enumerate((-1.8, 0.0, 1.8)):
        jitter = rng.uniform(-0.10, 0.10, 2)
        obstacles.append(_obstacle(
            f"parallel_rack_{index}", (jitter[0], y + jitter[1]), (4.9, 0.34)))
    return obstacles


def _cross(rng: np.random.Generator) -> list[ObstacleSpec]:
    obstacles = []
    for row, y in enumerate((-1.55, 1.55)):
        for column, x in enumerate((-3.0, 3.0)):
            jitter = rng.uniform(-0.08, 0.08, 2)
            obstacles.append(_obstacle(
                f"cross_rack_{row}_{column}", (x + jitter[0], y + jitter[1]),
                (1.85, 0.58)))
    return obstacles


def _islands(rng: np.random.Generator) -> list[ObstacleSpec]:
    obstacles = []
    for row, y in enumerate((-1.55, 1.25)):
        for column, x in enumerate((-4.2, -1.4, 1.4, 4.2)):
            jitter = rng.uniform(-0.10, 0.10, 2)
            obstacles.append(_obstacle(
                f"island_rack_{row}_{column}", (x + jitter[0], y + jitter[1]),
                (0.62, 0.48)))
    return obstacles


def _pallets(rng: np.random.Generator, family: str) -> list[ObstacleSpec]:
    lanes = {
        "parallel": ((-5.8, 3.65), (4.8, -4.15)),
        "cross": ((-5.8, 3.7), (4.8, -4.15)),
        "islands": ((-5.8, 3.65), (4.8, -4.15)),
    }
    obstacles = []
    for index, center in enumerate(lanes[family]):
        jitter = rng.uniform(-0.08, 0.08, 2)
        obstacles.append(_obstacle(
            f"{family}_pallet_{index}",
            (center[0] + jitter[0], center[1] + jitter[1]),
            (0.30, 0.24), kind="pallet"))
    return obstacles


def generate_world(*, seed: int, family: str) -> WarehouseSpec:
    """Generate a canonical layout without consulting benchmark outcomes."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if family not in FAMILIES:
        raise ValueError(f"unknown warehouse family: {family}")
    rng = np.random.default_rng(seed)
    grammar = {"parallel": _parallel, "cross": _cross, "islands": _islands}[family]
    obstacles = grammar(rng) + _pallets(rng, family)
    return WarehouseSpec(seed=seed, family=family, obstacles=tuple(obstacles))


def _raster(spec: WarehouseSpec, *, footprint_radius: float, clearance: float,
            resolution: float = 0.10) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    xmin, ymin, xmax, ymax = spec.bounds
    width = math.ceil((xmax - xmin) / resolution)
    height = math.ceil((ymax - ymin) / resolution)
    yy, xx = np.indices((height, width))
    x = xmin + (xx + 0.5) * resolution
    y = ymin + (yy + 0.5) * resolution
    margin = footprint_radius + clearance
    blocked = ((x < xmin + margin) | (x > xmax - margin) |
               (y < ymin + margin) | (y > ymax - margin))
    for obstacle in spec.obstacles:
        left, bottom, right, top = obstacle.bounds
        blocked |= ((x >= left - margin) & (x <= right + margin) &
                    (y >= bottom - margin) & (y <= top + margin))
    stations = {
        name: (int((point[1] - ymin) // resolution),
               int((point[0] - xmin) // resolution))
        for name, point in STATIONS.items()
    }
    return blocked, stations


def _reachable(blocked: np.ndarray, source: tuple[int, int]) -> set[tuple[int, int]]:
    if blocked[source]:
        return set()
    seen = {source}
    queue = deque([source])
    while queue:
        row, column = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = row + dr, column + dc
            if (0 <= neighbor[0] < blocked.shape[0] and
                    0 <= neighbor[1] < blocked.shape[1] and
                    not blocked[neighbor] and neighbor not in seen):
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def validate_world(spec: WarehouseSpec, *, footprint_radius: float,
                   clearance: float, orders: tuple[str, ...]) -> FeasibilityReport:
    """Validate station connectivity in independently rasterized configuration space."""
    if footprint_radius <= 0 or clearance < 0:
        raise ValueError("footprint and clearance must be physical distances")
    if not orders or any(order not in {"bay_a", "bay_b", "bay_c"} for order in orders):
        raise ValueError("orders must name receiving bays")
    blocked, stations = _raster(spec, footprint_radius=footprint_radius,
                                clearance=clearance)
    reachable = _reachable(blocked, stations["depot"])
    required = ("depot", "pickup", *orders)
    admitted = tuple(name for name in required if stations[name] in reachable)
    feasible = len(admitted) == len(required)
    return FeasibilityReport(feasible=feasible, orders=tuple(orders),
                             min_clearance_m=clearance,
                             reachable_stations=admitted)
