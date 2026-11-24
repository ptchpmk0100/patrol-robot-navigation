"""How well a scan fits a map (ticket 36), the quantity the localization monitor watches: the share of scan endpoints that fall on, or next to,
an occupied cell of the map. numpy only, so the ROS node and the unit tests use the same code."""
import numpy as np


def occupied_dilated(grid, tolerance_cells=1):
    """Boolean array: True where the cell or any neighbour within tolerance_cells is occupied (>= 65)."""
    occ = grid >= 65
    out = occ.copy()
    for dr in range(-tolerance_cells, tolerance_cells + 1):
        for dc in range(-tolerance_cells, tolerance_cells + 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.zeros_like(occ)
            src = occ[max(0, -dr):occ.shape[0] - max(0, dr), max(0, -dc):occ.shape[1] - max(0, dc)]
            shifted[max(0, dr):max(0, dr) + src.shape[0], max(0, dc):max(0, dc) + src.shape[1]] = src
            out |= shifted
    return out


def hit_ratio(dilated, res, ox, oy, pts_xy):
    """pts_xy: (N, 2) points in the map frame; dilated from occupied_dilated. Points outside the map count as misses. None for no points."""
    if len(pts_xy) == 0:
        return None
    cols = np.floor((pts_xy[:, 0] - ox) / res).astype(int)
    rows = np.floor((pts_xy[:, 1] - oy) / res).astype(int)
    h, w = dilated.shape
    inside = (rows >= 0) & (cols >= 0) & (rows < h) & (cols < w)
    hits = np.zeros(len(pts_xy), dtype=bool)
    hits[inside] = dilated[rows[inside], cols[inside]]
    return float(hits.mean())
