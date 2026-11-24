"""The 3D odometry candidates. Each runner reads a recording and returns [(t_s, 4x4 pose of the LiDAR frame relative to its first scan)].
Fixed settings are written here, before the bake-off run; they were smoke-tested on a development seed outside the rule's seeds."""
import numpy as np

from .recording import read_imu, read_scans

SCAN_PERIOD_S = 0.1
MAX_RANGE_M = 30.0        # the sensor's range
MIN_RANGE_M = 0.5         # beyond the robot's own parts
# the Gazebo gpu_lidar renders a whole scan at one instant, so the data has no motion distortion: deskewing is off for every candidate


def run_kiss_icp(folder):
    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP

    cfg = load_config(None)
    cfg.data.max_range = MAX_RANGE_M
    cfg.data.min_range = MIN_RANGE_M
    cfg.data.deskew = False
    cfg.mapping.voxel_size = MAX_RANGE_M / 100.0     # the library default for this range (0.3 m); 0.1, 0.2 and 0.3 were tried on the development seed 11, 0.3 was best
    odom = KissICP(config=cfg)
    traj = []
    for t_ns, xyz in read_scans(folder):
        odom.register_frame(xyz.astype(np.float64), np.zeros(0))
        traj.append((t_ns * 1e-9, odom.last_pose.copy()))
    return traj


def run_rko_lio(folder):
    from rko_lio import LIO
    from rko_lio.config import LIOConfig

    # double_downsample off: the documented setting for sparse (16-beam) LiDARs; voxel 0.3 m. Both chosen on the development seed 11, not on the rule seeds
    cfg = LIOConfig(deskew=False, max_range=MAX_RANGE_M, min_range=MIN_RANGE_M, voxel_size=0.3, double_downsample=False)
    lio = LIO(cfg)
    imu_t, imu_v = read_imu(folder)
    i = 0
    traj = []
    period_ns = int(SCAN_PERIOD_S * 1e9)
    for t_ns, xyz in read_scans(folder):
        # the scan stamp is its end; spread the point times over the scan period (needed by the interface, unused with deskew off)
        pt = np.linspace(t_ns - period_ns, t_ns, len(xyz), endpoint=True).astype(np.int64)
        while i < len(imu_t) and imu_t[i] <= t_ns:
            lio.add_imu_measurement(imu_v[i, :3], imu_v[i, 3:], int(imu_t[i]))
            i += 1
        if len(xyz) == 0:
            continue
        lio.register_scan(xyz.astype(np.float64), pt, start_time_ns=t_ns - period_ns, end_time_ns=t_ns)
        traj.append((t_ns * 1e-9, np.asarray(lio.pose()).copy()))
    return traj


RUNNERS = {"kiss-icp": run_kiss_icp, "rko-lio": run_rko_lio}
