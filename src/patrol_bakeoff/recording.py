"""Reader for the sensor recording written by ros2_ws/src/patrol_sim/scripts/sensor_logger.py (format described there)."""
import json
import struct
from pathlib import Path

import numpy as np

POINTS_HEAD = struct.Struct("<qi")
IMU_ROW = np.dtype([("t_ns", "<i8"), ("v", "<f8", (6,))])


def read_meta(folder):
    return json.loads((Path(folder) / "meta.json").read_text())


def read_scans(folder):
    """Yield (t_ns, xyz) for every scan, xyz a float32 (n, 3) array in the lidar frame."""
    buf = memoryview((Path(folder) / "points.bin").read_bytes())
    pos = 0
    while pos < len(buf):
        if pos + POINTS_HEAD.size > len(buf):
            raise ValueError(f"{folder}/points.bin: truncated record header at byte {pos}")
        t_ns, n = POINTS_HEAD.unpack_from(buf, pos)
        pos += POINTS_HEAD.size
        end = pos + n * 12
        if end > len(buf):
            raise ValueError(f"{folder}/points.bin: truncated scan at byte {pos}")
        yield t_ns, np.frombuffer(buf[pos:end], dtype=np.float32).reshape(n, 3)
        pos = end


def read_imu(folder):
    """Return (t_ns int64 (m,), values float64 (m, 6)): ax ay az gx gy gz."""
    raw = np.fromfile(Path(folder) / "imu.bin", dtype=IMU_ROW)
    return raw["t_ns"].copy(), raw["v"].copy()
