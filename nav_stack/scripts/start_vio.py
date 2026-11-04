#!/usr/bin/env python3
"""Start OpenVINS (monocular) with a config generated from what the sim publishes.

Waits for /tf_static (base_link -> camera_optical, which carries CAM_TILT) and /camera/camera_info,
writes estimator_config.yaml + kalibr_imucam_chain.yaml + kalibr_imu_chain.yaml to OUT_DIR; OvSupervisor
then runs ov_msckf's run_subscribe_msckf in namespace /ov_msckf. The IMU is base_link itself
(nav_ros_io.py publishes /imu/data in base_link), so T_cam_imu is the inverse of that TF.
Sim intrinsics / extrinsics are exact -> only the camera time offset is calibrated online.
Used by nav_bridge.py (one process for all the nav stack's own nodes).
"""
import os
import subprocess
import time

import numpy as np
import rclpy
from rclpy.node import Node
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


def write_config(tf, info):
    """Write the OpenVINS config for this camera TF / camera_info; returns the command that runs it."""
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
  update_rate: 200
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
    return args


def wait_inputs(node):
    """Spin `node` until the camera TF and camera_info have arrived."""
    got = {}

    def on_tf(m):
        for t in m.transforms:
            if t.header.frame_id == "base_link" and t.child_frame_id == "camera_optical":
                got["tf"] = t.transform

    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subs = [node.create_subscription(TFMessage, "/tf_static", on_tf, latched),
            node.create_subscription(CameraInfo, "/camera/camera_info", lambda m: got.setdefault("info", m), 2)]
    print("[start_vio] waiting for /tf_static base_link->camera_optical and /camera/camera_info ...", flush=True)
    while rclpy.ok() and not ("tf" in got and "info" in got):
        rclpy.spin_once(node, timeout_sec=0.5)
    for sub in subs:
        node.destroy_subscription(sub)
    return got["tf"], got["info"]


MAX_SPEED = 3.0   # m/s; faster than the robot can go = diverged


class OvSupervisor(Node):
    """Runs OpenVINS and restarts it when it diverges (estimated speed > MAX_SPEED) or exits. It diverges
    after the sim teleports the robot back to the start between episodes (2026-11-04: z ran off to
    -5000 m), and on a real robot a diverged filter needs a restart too. The robot stands still at the
    start of every episode / until VIO is up (viplanner_control NAV_HOLD_STEPS), which the static init
    needs. A restart also clears the elevation map: the new VIO starts a new odom frame."""

    def __init__(self, args):
        super().__init__("ov_supervisor")
        from std_srvs.srv import Trigger
        from nav_msgs.msg import Odometry
        self.args, self.proc, self.bad, self.since, self.restart_at = args, None, False, 0.0, 0.0
        self.Trigger = Trigger
        self.clear_map = self.create_client(Trigger, "/elevation_mapping_cupy/clear_map")
        self.create_subscription(Odometry, "/ov_msckf/odomimu", self.on_odom, 10)
        self.create_timer(0.2, self.tick)

    def on_odom(self, m):
        if time.monotonic() - self.since < 3.0:
            return   # late messages of the killed process would trigger another restart at once
        v = m.twist.twist.linear
        if (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5 > MAX_SPEED:
            self.bad = True

    def tick(self):
        now = time.monotonic()
        if self.proc is None:
            if now >= self.restart_at:
                self.bad, self.since = False, now
                self.proc = subprocess.Popen(self.args)
                print(f"[start_vio] OpenVINS started (pid {self.proc.pid})", flush=True)
            return
        if self.proc.poll() is None and not self.bad:
            return
        print(f"[start_vio] OpenVINS {'diverged' if self.bad else f'exited ({self.proc.returncode})'} -> restarting",
              flush=True)
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc, self.restart_at = None, now + 1.0
        if self.clear_map.service_is_ready():
            self.clear_map.call_async(self.Trigger.Request())
