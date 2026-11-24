#!/usr/bin/env python3
"""Sensor logger (ticket 28, bake-off): records the 3D LiDAR cloud and the IMU with simulation time into a folder, so every 3D odometry
candidate can be fed the identical data afterwards. Harness side: it only listens, never publishes, and is not part of the stack under test.

Folder layout (read back by patrol_bakeoff.recording):
  points.bin   per scan: <q t_ns, <i n, then n x 3 float32 (x, y, z in the lidar frame); points without a return are dropped
  imu.bin      per sample: <q t_ns, then 6 float64: ax ay az gx gy gz (base_link frame)
  meta.json    written at the end: counts, first and last time, frame ids
usage: sensor_logger.py --out DIR --ros-args -p use_sim_time:=true
"""
import argparse, json, os, struct

import numpy as np

POINTS_HEAD = struct.Struct("<qi")
IMU_ROW = struct.Struct("<q6d")


def encode_scan(t_ns, xyz):
    """xyz: (N, 3) array; rows with a non-finite value are dropped. Returns the bytes of one points.bin record."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    return POINTS_HEAD.pack(int(t_ns), len(xyz)) + np.ascontiguousarray(xyz).tobytes()


def encode_imu(t_ns, accel, gyro):
    return IMU_ROW.pack(int(t_ns), *map(float, accel), *map(float, gyro))


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2
    from sensor_msgs_py import point_cloud2

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args, ros_args = ap.parse_known_args()
    os.makedirs(args.out, exist_ok=False)

    class Logger(Node):
        def __init__(self):
            super().__init__("sensor_logger")
            self.points = open(os.path.join(args.out, "points.bin"), "wb")
            self.imu = open(os.path.join(args.out, "imu.bin"), "wb")
            self.meta = {"scans": 0, "imu": 0, "first_t_ns": None, "last_t_ns": None, "cloud_frame": None, "imu_frame": None, "points_total": 0}
            qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(PointCloud2, "/points", self.on_points, qos)
            self.create_subscription(Imu, "/imu", self.on_imu, qos)

        def stamp(self, header):
            return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec

        def touch(self, t):
            if self.meta["first_t_ns"] is None:
                self.meta["first_t_ns"] = t
            self.meta["last_t_ns"] = max(t, self.meta["last_t_ns"] or 0)

        def on_points(self, m):
            t = self.stamp(m.header)
            arr = point_cloud2.read_points(m, field_names=("x", "y", "z"), skip_nans=True)
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1) if arr.dtype.names else np.asarray(arr)
            rec = encode_scan(t, xyz)
            self.points.write(rec)
            self.meta["scans"] += 1
            self.meta["points_total"] += (len(rec) - POINTS_HEAD.size) // 12
            self.meta["cloud_frame"] = m.header.frame_id
            self.touch(t)

        def on_imu(self, m):
            t = self.stamp(m.header)
            a, g = m.linear_acceleration, m.angular_velocity
            self.imu.write(encode_imu(t, (a.x, a.y, a.z), (g.x, g.y, g.z)))
            self.meta["imu"] += 1
            self.meta["imu_frame"] = m.header.frame_id

        def close(self):
            self.points.close()
            self.imu.close()
            with open(os.path.join(args.out, "meta.json"), "w") as f:
                json.dump(self.meta, f, indent=1)

    rclpy.init(args=ros_args)
    node = Logger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()


if __name__ == "__main__":
    main()
