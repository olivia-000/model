"""Sensor topics for the route-1 nav stack (user decision 2026-11-04): elevation_mapping_cupy + OpenVINS
monocular VIO in the Jazzy container (nav_stack/), fed from here. Topics approved by the user:
    /clock                rosgraph_msgs/Clock     every IMU sample (sim time; the nav stack uses use_sim_time)
    /imu/data             sensor_msgs/Imu         every physics step, decimated to IMU_HZ, frame base_link
    /camera/gray          sensor_msgs/Image mono8 for OpenVINS, every GRAY_EVERY control steps
    /camera/depth         sensor_msgs/Image 32FC1 for elevation mapping (depth_image_proc -> points)
    /camera/camera_info   sensor_msgs/CameraInfo  pinhole, square pixels, same camera as both images
    /tf_static            base_link -> camera_optical (incl. CAM_TILT)
and it reads back
    /vio/odom             nav_msgs/Odometry       OpenVINS' estimate, relayed by nav_stack/vio_relay.py
    /elevation/height     sensor_msgs/Image 32FC1 robot-centred height grid (nav_stack/elevation_relay.py)

The IMU is the articulation's base state read in a PhysX step callback: gyro = body angular velocity,
accelerometer = specific force (finite difference of the world linear velocity minus gravity), both
in the base frame, plus white noise. Needs VIPLANNER_PHYSICS_HZ >= 200 to be usable by OpenVINS (200 is what is run: 500 made the sim ~9 fps)
(at the default 60 Hz it still publishes, with a warning).

The ViPlanner camera is not attached to the robot: viplanner_control moves it every control step to
the pose of the base read at the start of that step. An image read after update k shows the base pose
of step k-2 -- set_camera_time() records the placement times and images are stamped accordingly.
"""
import array
import contextlib
import math
import warnings

import numpy as np

GRAVITY = 9.81


def _stamp(t):
    from builtin_interfaces.msg import Time
    s = int(math.floor(t))
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)) % 1000000000)


@contextlib.contextmanager
def _warnings_off():
    with warnings.catch_warnings():   # nanmax / nanmin over all-NaN windows (unobserved cells)
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _quat_rotate_inverse_wxyz(q, v):
    w, x, y, z = q
    u = np.array([x, y, z])
    return v * (2.0 * w * w - 1.0) - np.cross(u, v) * w * 2.0 + u * np.dot(u, v) * 2.0


class NavRosIO:
    def __init__(self, node, dog_art, physics_hz, cam_res, cam_hfov_deg, cam_local_pos, cam_local_quat_wxyz,
                 imu_hz=200.0, gyro_noise=1.7e-4, accel_noise=2.0e-3, seed=0):
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, Imu
        from tf2_msgs.msg import TFMessage

        self._node, self._art = node, dog_art
        self._Clock, self._Imu, self._Image, self._CameraInfo = Clock, Imu, Image, CameraInfo
        self._clock_pub = node.create_publisher(Clock, "/clock", 10)
        self._imu_pub = node.create_publisher(Imu, "/imu/data", 200)
        self._gray_pub = node.create_publisher(Image, "/camera/gray", 2)
        self._depth_pub = node.create_publisher(Image, "/camera/depth", 2)
        self._info_pub = node.create_publisher(CameraInfo, "/camera/camera_info", 2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._tf_static_pub = node.create_publisher(TFMessage, "/tf_static", latched)
        self.vio = None          # latest /vio/odom: (t, pos xyz, quat wxyz) in the VIO odom frame
        self.height = None       # latest /elevation/height Image
        self._truth = []         # recent (t, pos, quat) ground truth, see record_truth()
        self._align = None       # VIO odom -> world: (R, t, yaw quat)
        self._vio_after = 0.0    # ignore VIO estimates stamped before this (see reset_vio)
        self._haz = None         # hazard cells of the latest elevation map, see _update_hazards()
        node.create_subscription(Odometry, "/vio/odom", self._on_vio, 10)
        node.create_subscription(Image, "/elevation/height", lambda m: setattr(self, "height", m), 1)

        self.t = 0.0             # sim time [s], advanced by the PhysX step callback
        self._cam_times = []     # sim times of the last three camera placements
        self._img_t = 0.0        # ... the one the frame read now shows (see set_camera_time)
        self._dt_phys = 1.0 / physics_hz
        self._decim = max(1, int(round(physics_hz / imu_hz)))
        if physics_hz < 200:
            print(f"[nav_io] WARNING: physics {physics_hz:.0f} Hz -> IMU {physics_hz / self._decim:.0f} Hz; "
                  "OpenVINS needs >= 200 Hz (set PHYSICS_HZ=500)")
        self._n_phys = 0
        self._prev_v = None      # base velocity at the last IMU message
        self._w_sum, self._t_sum = np.zeros(3), 0.0   # body-rate integral / time since then
        self._rng = np.random.default_rng(seed)
        self._gyro_sd = gyro_noise * math.sqrt(physics_hz / self._decim)    # noise density -> per sample
        self._accel_sd = accel_noise * math.sqrt(physics_hz / self._decim)

        w, h = cam_res
        f = w / (2.0 * math.tan(math.radians(cam_hfov_deg) / 2.0))
        info = CameraInfo()
        info.header.frame_id = "camera_optical"
        info.width, info.height = w, h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, w / 2.0, 0.0, 0.0, f, h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        self._info = info
        self.intrinsics = (f, f, w / 2.0, h / 2.0)
        self._publish_camera_tf(cam_local_pos, cam_local_quat_wxyz)

        import omni.physx
        self._sub = omni.physx.get_physx_interface().subscribe_physics_step_events(self._on_physics_step)
        print(f"[nav_io] /clock + /imu/data at {physics_hz / self._decim:.0f} Hz, /camera/gray /camera/depth "
              f"/camera/camera_info (f={f:.1f}px), subscribed /vio/odom /elevation/height")

    def _publish_camera_tf(self, pos, q_wxyz):
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage
        # Isaac "world" camera axes (x fwd, y left, z up) -> ROS optical (z fwd, x right, y down)
        q_opt = (0.5, -0.5, 0.5, -0.5)
        q = _quat_mul(q_wxyz, q_opt)
        tf = TransformStamped()
        tf.header.stamp = _stamp(0.0)
        tf.header.frame_id, tf.child_frame_id = "base_link", "camera_optical"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, pos)
        r = tf.transform.rotation
        r.w, r.x, r.y, r.z = map(float, q)
        self._tf_static_pub.publish(TFMessage(transforms=[tf]))

    def _on_physics_step(self, dt):
        self.t += dt
        self._n_phys += 1
        try:
            _, quat = self._art.get_world_poses()
            q = np.asarray(quat, dtype=np.float64)[0]
            vel = np.asarray(self._art.get_velocities(), dtype=np.float64)[0]
        except Exception:
            return
        v, w = vel[:3], vel[3:]
        # Average over the samples since the last message, like a real IMU's anti-aliasing filter: the
        # foot impacts are single-physics-step spikes, and sending one instantaneous value per message
        # integrated to a velocity far from the truth (VIO drifted 8 m while the robot stood still).
        # Mean acceleration = velocity change / time, so the integral matches the sim exactly.
        self._w_sum = self._w_sum + _quat_rotate_inverse_wxyz(q, w) * dt
        self._t_sum += dt
        if self._n_phys % self._decim:
            return
        if self._prev_v is None or self._t_sum <= 0:
            self._prev_v, self._w_sum, self._t_sum = v, np.zeros(3), 0.0
            return
        acc = (v - self._prev_v) / self._t_sum
        w_body = self._w_sum / self._t_sum
        self._prev_v, self._w_sum, self._t_sum = v, np.zeros(3), 0.0
        stamp = _stamp(self.t)
        self._clock_pub.publish(self._Clock(clock=stamp))
        gyro = w_body + self._rng.normal(0.0, self._gyro_sd, 3)
        f = _quat_rotate_inverse_wxyz(q, acc + np.array([0.0, 0.0, GRAVITY])) + self._rng.normal(0.0, self._accel_sd, 3)
        m = self._Imu()
        m.header.stamp, m.header.frame_id = stamp, "base_link"
        m.orientation_covariance[0] = -1.0     # no orientation estimate
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, f)
        self._imu_pub.publish(m)

    def set_camera_time(self):
        """Call right after placing the camera each control step. An image read in that step shows the
        pose placed TWO steps earlier: first assumed one, and OpenVINS' online calibration then put the
        camera-IMU offset at -0.018..-0.021 s, one more control step (2026-11-04)."""
        self._cam_times.append(self.t)
        del self._cam_times[:-3]
        self._img_t = self._cam_times[0]

    def publish_gray(self, rgba):
        g = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]).astype(np.uint8)
        self._publish_image(g, "mono8", 1)

    def publish_depth(self, depth):
        d = np.ascontiguousarray(depth, dtype=np.float32)
        d[~np.isfinite(d)] = 0.0       # depth_image_proc: 0 = no return
        self._publish_image(d, "32FC1", 4)

    def _publish_image(self, arr, encoding, bpp):
        h, w = arr.shape[:2]
        m = self._Image()
        m.header.stamp, m.header.frame_id = _stamp(self._img_t), "camera_optical"
        m.height, m.width, m.encoding, m.is_bigendian, m.step = h, w, encoding, 0, w * bpp
        # array('B'), not bytes: rclpy checks a bytes value element by element in Python -- that one line
        # was 47 % of the sim's time (py-spy, 2026-11-04); viplanner_control's /camera/rgb does the same
        m.data = array.array("B", arr.tobytes())
        (self._gray_pub if encoding == "mono8" else self._depth_pub).publish(m)
        self._info.header.stamp = m.header.stamp
        self._info_pub.publish(self._info)

    def _on_vio(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if t < self._vio_after:
            return
        if self.vio is not None and t - self.vio[0] > 2.0:
            self._align = None   # a gap: OpenVINS was restarted, its odom frame starts over
        self.vio = (t, np.array([p.x, p.y, p.z]), np.array([o.w, o.x, o.y, o.z]))
        if self._align is None and self._truth:
            # VIO's odom frame is gravity-aligned with its origin / yaw wherever it initialised; tie it to
            # the world once, at the first estimate, with the base pose of that moment (on the real robot
            # this is "the map frame is where the robot started")
            tt, tp, tq = min(self._truth, key=lambda e: abs(e[0] - t))
            dyaw = _yaw(tq) - _yaw(self.vio[2])
            c, s = math.cos(dyaw), math.sin(dyaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            self._align = (R, tp - R @ self.vio[1], np.array([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)]))
            print(f"[nav_io] VIO aligned to world at t={t:.2f}s (truth sample {tt:.2f}s): yaw offset "
                  f"{math.degrees(dyaw):+.1f} deg")

    def record_truth(self, pos, quat_wxyz):
        """Ground-truth base pose of this control step: only for aligning VIO once and for error prints."""
        self._truth.append((self.t, np.asarray(pos, dtype=np.float64).copy(), np.asarray(quat_wxyz, dtype=np.float64).copy()))
        if len(self._truth) > 200:
            self._truth.pop(0)

    def reset_vio(self):
        """Forget the current VIO session (episode reset teleports the robot): estimates older than now
        are ignored, and the next one re-aligns to the world."""
        self.vio, self._align, self._vio_after = None, None, self.t + 1.0

    def vio_live(self):
        """VIO is initialised, aligned to the world and its last estimate is < 1 s old."""
        return self.vio is not None and self._align is not None and self.t - self.vio[0] < 1.0

    def vio_world(self):
        """Latest VIO base pose in the world frame: (t, pos, quat wxyz), or None before it initialises."""
        if self.vio is None or self._align is None:
            return None
        R, tr, qz = self._align
        t, p, q = self.vio
        return t, R @ p + tr, _quat_mul(qz, q)

    # ---- OBSTACLE=elevation: hazards from /elevation/height instead of the scene's aabbs ----
    # A cell is a hazard when some cell within HAZARD_NB_CELLS differs from it by more than STEP_MAX
    # (a wall face, an obstacle, a flight's open side), so one riser (0.15-0.18 m) is not. The hazard
    # "drop"s (its low neighbour is below the ground the robot stands on) play the virtual edge strips.
    STEP_MAX = 0.28           # m
    HAZARD_NB_CELLS = 2       # 0.1 m at 0.05 m cells
    HAZARD_RADIUS = 1.5       # m, search radius around the robot

    def _update_hazards(self):
        m = self.height
        if m is None or (self._haz is not None and self._haz["stamp"] == (m.header.stamp.sec, m.header.stamp.nanosec)):
            return
        _, cx, cy, res = m.header.frame_id.split(";")
        cx, cy, res = float(cx), float(cy), float(res)
        h = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)
        k = self.HAZARD_NB_CELLS
        pad = np.pad(h, k, mode="constant", constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(pad, (2 * k + 1, 2 * k + 1))
        with np.errstate(invalid="ignore"), _warnings_off():
            hi = np.nanmax(win, axis=(2, 3))
            lo = np.nanmin(win, axis=(2, 3))
        rise, drop = hi - h, h - lo
        hazard = np.isfinite(h) & ((rise > self.STEP_MAX) | (drop > self.STEP_MAX))
        r, c = np.nonzero(hazard)
        # grid_map cell (r, c) -> odom xy (see nav_stack/scripts/elevation_relay.py)
        ox = cx + ((m.height - 1) / 2.0 - r) * res
        oy = cy + ((m.width - 1) / 2.0 - c) * res
        self._haz = {"stamp": (m.header.stamp.sec, m.header.stamp.nanosec), "xy": np.stack([ox, oy], 1),
                     "h": h[r, c], "drop": drop[r, c] > self.STEP_MAX, "n_obs": int(np.isfinite(h).sum())}

    def nearest_hazard(self, x, y, z_ground):
        """Like viplanner_control's _nearest_wall, from the elevation map: (dist, dx, dy, box, is_drop) in
        the world frame, box = xy extent of the hazard cells within 0.5 m of the nearest one. (1e9, 0, 0,
        None, False) when there is no map / no VIO alignment yet / nothing within HAZARD_RADIUS."""
        self._update_hazards()
        none = (1e9, 0.0, 0.0, None, False)
        if self._haz is None or self._align is None or not len(self._haz["xy"]):
            return none
        R, tr, _ = self._align
        xy = self._haz["xy"] @ R[:2, :2].T + tr[:2]
        hz = self._haz["h"] + tr[2]
        # ignore what is far over the head (the next floor seen from below) and the robot's own cell rows
        keep = hz < z_ground + 1.5
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        keep &= d < self.HAZARD_RADIUS
        if not keep.any():
            return none
        i = np.flatnonzero(keep)[np.argmin(d[keep])]
        near = keep & (np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]) < 0.5)
        box = (float(xy[near, 0].min()), float(xy[near, 0].max()), float(xy[near, 1].min()), float(xy[near, 1].max()))
        is_drop = bool(self._haz["drop"][i]) and abs(float(hz[i]) - z_ground) < self.STEP_MAX
        return float(d[i]), float(x - xy[i, 0]), float(y - xy[i, 1]), box, is_drop

    def spin(self, rclpy, max_callbacks=20):
        for _ in range(max_callbacks):
            if not rclpy.spin_once(self._node, timeout_sec=0.0):
                break

    def close(self):
        self._sub = None
