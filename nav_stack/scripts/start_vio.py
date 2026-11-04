#!/usr/bin/env python3
"""Start OpenVINS (monocular) with a config generated from what the sim publishes.

Waits for /tf_static (base_link -> camera_optical, which carries CAM_TILT) and /camera/camera_info,
writes estimator_config.yaml + kalibr_imucam_chain.yaml + kalibr_imu_chain.yaml to OUT_DIR, then
execs ov_msckf's run_subscribe_msckf in namespace /ov_msckf. The IMU is base_link itself
(nav_ros_io.py publishes /imu/data in base_link), so T_cam_imu is the inverse of that TF.
Sim intrinsics / extrinsics / time offset are exact -> online calibration is off.
"""
import os
import sys

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo
from tf2_msgs.msg import TFMessage

OUT_DIR = os.environ.get("OV_CONFIG_DIR", "/tmp/ov_config")
HERE = os.path.dirname(os.path.abspath(__file__))
# IMU noise: nav_ros_io.py adds white noise 1.7e-4 rad/s/sqrt(Hz) (gyro) and 2e-3 m/s^2/sqrt(Hz) (accel)
# and no bias; the accel also sees the foot impacts of the gait, so its density is inflated a lot.
GYRO_ND, GYRO_RW = 1.0e-3, 1.0e-5
ACCEL_ND, ACCEL_RW = 2.0e-2, 1.0e-4


def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wait_inputs():
    rclpy.init()
    node = rclpy.create_node("ov_config_writer")
    got = {}

    def on_tf(m):
        for t in m.transforms:
            if t.header.frame_id == "base_link" and t.child_frame_id == "camera_optical":
                got["tf"] = t.transform

    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(TFMessage, "/tf_static", on_tf, latched)
    node.create_subscription(CameraInfo, "/camera/camera_info", lambda m: got.setdefault("info", m), 2)
    print("[start_vio] waiting for /tf_static base_link->camera_optical and /camera/camera_info ...", flush=True)
    while rclpy.ok() and not ("tf" in got and "info" in got):
        rclpy.spin_once(node, timeout_sec=0.5)
    node.destroy_node()
    rclpy.shutdown()
    return got["tf"], got["info"]


def main():
    tf, info = wait_inputs()
    r, p = tf.rotation, tf.translation
    R_bc = quat_to_R(r.x, r.y, r.z, r.w)            # camera_optical axes in base_link
    t_bc = np.array([p.x, p.y, p.z])
    T_cam_imu = np.eye(4)
    T_cam_imu[:3, :3] = R_bc.T
    T_cam_imu[:3, 3] = -R_bc.T @ t_bc
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = "\n".join("    - [" + ", ".join(f"{v:.9f}" for v in row) + "]" for row in T_cam_imu)
    with open(f"{OUT_DIR}/kalibr_imucam_chain.yaml", "w") as f:
        f.write(f"""%YAML:1.0

cam0:
  T_cam_imu:
{rows}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [{fx:.6f}, {fy:.6f}, {cx:.6f}, {cy:.6f}]
  resolution: [{info.width}, {info.height}]
  rostopic: /camera/gray
  timeshift_cam_imu: 0.0
""")
    eye = "\n".join(f"    - [{', '.join('1.0' if i == j else '0.0' for j in range(3))}]" for i in range(3))
    zero = "\n".join("    - [0.0, 0.0, 0.0]" for _ in range(3))
    with open(f"{OUT_DIR}/kalibr_imu_chain.yaml", "w") as f:
        f.write(f"""%YAML:1.0

imu0:
  T_i_b:
    - [1.0, 0.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  accelerometer_noise_density: {ACCEL_ND}
  accelerometer_random_walk: {ACCEL_RW}
  gyroscope_noise_density: {GYRO_ND}
  gyroscope_random_walk: {GYRO_RW}
  rostopic: /imu/data
  time_offset: 0.0
  update_rate: 250
  model: "kalibr"
  Tw:
{eye}
  R_IMUtoGYRO:
{eye}
  Ta:
{eye}
  R_IMUtoACC:
{eye}
  Tg:
{zero}
""")
    with open(f"{HERE}/../config/ov_estimator_template.yaml") as src, open(f"{OUT_DIR}/estimator_config.yaml", "w") as dst:
        dst.write(src.read())
    print(f"[start_vio] wrote {OUT_DIR}: f=({fx:.1f},{fy:.1f}) c=({cx:.1f},{cy:.1f}) {info.width}x{info.height}, "
          f"camera at {np.round(t_bc, 3).tolist()} in base_link", flush=True)
    args = ["ros2", "run", "ov_msckf", "run_subscribe_msckf", "--ros-args", "-r", "__ns:=/ov_msckf",
            "-p", f"config_path:={OUT_DIR}/estimator_config.yaml", "-p", "use_sim_time:=true",
            "-p", "use_stereo:=false", "-p", "max_cameras:=1", "-p", "verbosity:=INFO",
            "-p", "publish_global_to_imu_tf:=false", "-p", "publish_calibration_tf:=false"]
    sys.stdout.flush()
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
