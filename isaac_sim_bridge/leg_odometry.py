"""Body height from the legs alone (user request 2026-10-14: "先做腿部里程計估高度").

Everything here is what the real robot has: joint encoders, the robot's own URDF (link geometry),
the IMU (gravity direction and vertical acceleration) and joint torques (motor current). No world
pose from the simulator.

Idea: a planted foot does not move in the world, so its height below the base (along gravity)
changes only because the base moved. That velocity is fused with the IMU's vertical acceleration in
a small Kalman filter (LegHeightOdometry), which also carries the estimate through moments with no
foot reliably down.

Contact is taken from the joint torques (foot_up_forces): the sim's foot ContactSensors read
"no foot down" ~30% of the time on growin and gave metres of error.

Simulation note (2026-10-15): run with PHYSICS_HZ=500. At the default 60 Hz physics the torques the
sim reports are coarse and the same estimator drifts by metres.

The old estimate in viplanner_control (go2_foot_positions_body_frame) used Go2's link lengths and
axis signs and ignored body tilt; on growin it ran the wrong way (-10.6 m for a real +8.6 m climb).
Here the leg chain is read from the URDF itself, and heights are taken along gravity, not body z.
"""
import struct
import xml.etree.ElementTree as ET

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
CHAIN = ("hip_joint", "thigh_joint", "calf_joint", "foot_joint")


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def load_stl_vertices(path):
    """Unique vertices (n, 3) of a binary STL mesh."""
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[80:84])[0]
    tri = np.frombuffer(d[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return np.unique(tri["v"].reshape(-1, 3).astype(np.float64), axis=0)


class LegKinematics:
    """Foot positions in the base frame from joint angles, chain taken from a URDF."""

    def __init__(self, urdf_path):
        joints = {j.get("name"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
        self.chains = []
        for leg in LEGS:
            chain = []
            for part in CHAIN:
                j = joints[f"{leg}_{part}"]
                o = j.find("origin")
                xyz = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
                rpy = [float(v) for v in ((o.get("rpy") if o is not None else None) or "0 0 0").split()]
                a = j.find("axis")
                axis = [float(v) for v in a.get("xyz").split()] if (a is not None and j.get("type") != "fixed") else None
                chain.append((xyz, _rpy(*rpy), axis))
            self.chains.append(chain)

    def feet(self, dof_pos):
        """dof_pos: (12,) hip/thigh/calf per leg in FL, FR, RL, RR order -> (4, 3) in the base frame."""
        out = np.zeros((4, 3))
        for i, chain in enumerate(self.chains):
            p, R, k = np.zeros(3), np.eye(3), 0
            for xyz, R_o, axis in chain:
                p = p + R @ xyz
                R = R @ R_o
                if axis is not None:
                    R = R @ _axis_angle(axis, float(dof_pos[i * 3 + k]))
                    k += 1
            out[i] = p
        return out

    def foot_rotations(self, dof_pos):
        """(4, 3, 3) foot link orientations in the base frame (same chain as feet())."""
        out = np.zeros((4, 3, 3))
        for i, chain in enumerate(self.chains):
            R, k = np.eye(3), 0
            for xyz, R_o, axis in chain:
                R = R @ R_o
                if axis is not None:
                    R = R @ _axis_angle(axis, float(dof_pos[i * 3 + k]))
                    k += 1
            out[i] = R
        return out

    def jacobians(self, dof_pos, eps=1e-4):
        """(4, 3, 3): d foot position (base frame) / d (hip, thigh, calf) per leg, numerically."""
        q = np.asarray(dof_pos, dtype=np.float64)
        base = self.feet(q)
        J = np.zeros((4, 3, 3))
        for k in range(12):
            dq = q.copy()
            dq[k] += eps
            J[k // 3, :, k % 3] = (self.feet(dq)[k // 3] - base[k // 3]) / eps
        return J

    def point_jacobians(self, dof_pos, offsets, eps=1e-4):
        """(4, 3, 3) like jacobians(), for a point fixed on each foot link: offsets (4, 3) in the foot
        frame (e.g. the mesh vertex touching the ground). J @ joint velocities = that point's velocity
        relative to the base -- a rolling foot's contact point included."""
        q = np.asarray(dof_pos, dtype=np.float64)

        def pts(qq):
            return self.feet(qq) + np.einsum("kij,kj->ki", self.foot_rotations(qq), offsets)

        base = pts(q)
        J = np.zeros((4, 3, 3))
        for k in range(12):
            dq = q.copy()
            dq[k] += eps
            J[k // 3, :, k % 3] = (pts(dq)[k // 3] - base[k // 3]) / eps
        return J


def foot_up_forces(kin, dof_pos, tau, gravity_body):
    """Ground push on each foot along "up" (N) from joint torques (motor current on the real robot):
    standing still, the motors' torque balances the ground force, tau = -J^T F."""
    g = np.asarray(gravity_body, dtype=np.float64)
    g = g / np.linalg.norm(g)
    J = kin.jacobians(dof_pos)
    tau = np.asarray(tau, dtype=np.float64).reshape(4, 3)
    out = np.zeros(4)
    for i in range(4):
        try:
            F = -np.linalg.solve(J[i].T, tau[i])
        except np.linalg.LinAlgError:
            continue
        out[i] = -(F @ g)
    return out


class LegHeightOdometry:
    """Base height: a vertical Kalman filter. The IMU's vertical acceleration predicts; the planted
    feet's kinematic velocity corrects.

    A foot is used only if it pushes the ground with more than contact_force (joint torque) now and
    last tick, AND its own vertical velocity under the prediction (base velocity + its velocity
    relative to the base) is within still_vel of zero. Climbing, a foot pushing off rises while still
    loaded; going down, a foot that has just landed is still sinking onto the step -- one shared
    3-sigma gate on the median let those through and the estimate ended 1 m high after one flight
    down (2026-10-15). If loaded feet keep failing that test for recover_ticks, the prediction itself
    is off: their median is taken as is.
    Offline (500 Hz recordings, 0.5 m/s^2 noise and +-0.1 m/s^2 bias on the acceleration): 2.3 m down
    -0.2 m, 3 m up -0.16 m, 9.2 m up -0.6 m.

    foot_meshes (user 2026-11-17, growin): the foot link's mesh per leg (LEGS order). The foot height
    is then the mesh's lowest point along gravity (the ground contact) instead of the link origin:
    growin's feet are round and off-centre, the origin of a planted foot rises 8-12 mm/s as it rolls
    and the estimate ran low (-0.61 / -1.34 m over 9 m up). settle_ticks: a foot corrects the height
    only from its settle_ticks-th tick loaded and still -- just after touchdown the contact point still
    sinks (-7 mm/s) going down. Offline, lowest point + settle_ticks=3: up +0.05 / +0.18 m over 9 m,
    down +0.28 / +0.22 / +0.12 m over 8-9 m (centre: -0.61 / -1.34, +0.42 / +0.93).

    2026-12-03 (user: fix the three bugs, use the motor velocities):
      - joint velocities given (update(dof_vel=, gyro_body=)): each foot's velocity relative to the base is
        J @ qdot at its contact point instead of the 50 Hz difference of its height, so the "still" test is
        not swamped by difference noise (27-48% of the time no foot passed it). base_vel holds the base
        velocity each foot implies (base frame), for the horizontal position.
      - consistency: with 3+ feet still, a foot whose implied base velocity is consist_vel off the
        median of the others is dropped (slipping).
      - recovery: the loaded feet taken after recover_ticks rejections now correct at once. Before, they
        still had to be planted settle_ticks in a row -- and the next tick they were rejected again (the
        velocity still wrong), so the recovery never corrected anything and the height locked up."""

    def __init__(self, urdf_path, contact_force=200.0, still_vel=0.2, acc_std=5.0, vel_std=0.1,
                 recover_ticks=15, foot_meshes=None, settle_ticks=1, consist_vel=0.3):
        self.kin = LegKinematics(urdf_path)
        self.foot_verts = [load_stl_vertices(m) for m in foot_meshes] if foot_meshes else None
        self.settle_ticks = int(settle_ticks)
        self.consist_vel = consist_vel
        self.contact_force, self.still_vel = contact_force, still_vel
        self.acc_std, self.vel_std, self.recover_ticks = acc_std, vel_std, recover_ticks
        self.reset(0.0)

    def reset(self, base_z):
        self.x = np.array([float(base_z), 0.0])   # base height, vertical velocity (odometry frame)
        self.P = np.diag([1e-4, 1e-2])
        self.prev_h = None                        # (4,) foot heights relative to the base, last tick
        self.prev_f = None                        # (4,) foot push forces, last tick
        self.planted = np.zeros(4, dtype=bool)
        self.base_vel = None                      # (4, 3) base velocity (base frame) if foot k is still; needs dof_vel
        self.age = np.zeros(4, dtype=int)         # ticks each foot has been planted in a row
        self.rejected = 0                         # ticks with loaded feet but none still
        self.recovered = 0
        self._miss = 0

    @property
    def base_z(self):
        return float(self.x[0])

    def update(self, dof_pos, gravity_body, joint_torque, acc_up, dt, dof_vel=None, gyro_body=None):
        """gravity_body: gravity direction in the base frame (IMU); joint_torque: (12,) N m (motor
        current); acc_up: base acceleration along "up" with gravity removed (IMU); dt: s since the
        last call; dof_vel: (12,) rad/s (motor velocity), None = difference the foot heights instead;
        gyro_body: base angular velocity in the base frame (IMU gyro), rad/s. Returns the base height."""
        g = np.asarray(gravity_body, dtype=np.float64)
        g = g / np.linalg.norm(g)
        p = self.kin.feet(dof_pos)
        off = np.zeros((4, 3))
        if self.foot_verts is not None:   # lowest mesh point along gravity = the ground contact
            R = self.kin.foot_rotations(dof_pos)
            off = np.array([V[np.argmax(V @ (R[k].T @ g))] for k, V in enumerate(self.foot_verts)])
            p = p + np.einsum("kij,kj->ki", R, off)
        h = -(p @ g)
        self.base_vel = None
        if dof_vel is not None:
            # a still contact point: 0 = v_base + w x p + J qdot (base frame)
            v_rel = np.einsum("kij,kj->ki", self.kin.point_jacobians(dof_pos, off),
                              np.asarray(dof_vel, dtype=np.float64).reshape(4, 3))
            w = np.zeros(3) if gyro_body is None else np.asarray(gyro_body, dtype=np.float64)
            self.base_vel = -(np.cross(w, p) + v_rel)
        f = foot_up_forces(self.kin, dof_pos, joint_torque, g)
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([0.5 * dt * dt, dt])
        self.x = A @ self.x + B * float(acc_up)
        self.P = A @ self.P @ A.T + self.acc_std ** 2 * np.outer(B, B)
        self.planted[:] = False
        recover = False
        if self.prev_h is not None and dt > 0:
            loaded = (f > self.contact_force) & (self.prev_f > self.contact_force)
            if self.base_vel is not None:
                v = self.base_vel @ (-g)                     # base vertical velocity if foot k is still
            else:
                v = -(h - self.prev_h) / dt
            still = loaded & (np.abs(v - self.x[1]) < self.still_vel)
            if self.base_vel is not None and still.sum() >= 3:
                k = np.where(still)[0]
                odd = np.array([np.linalg.norm(self.base_vel[i] - np.median(self.base_vel[k[k != i]], axis=0))
                                > self.consist_vel for i in k])
                if not odd.all():
                    still[k[odd]] = False
            if loaded.any() and not still.any():
                self.rejected += 1
                self._miss += 1
                if self._miss >= self.recover_ticks:
                    still = loaded
                    recover = True
                    self.recovered += 1
            if still.any():
                self._miss = 0
                self.planted = still
        self.age = np.where(self.planted, self.age + 1, 0)
        use = self.planted & ((self.age >= self.settle_ticks) | recover)
        if use.any():
            S = self.P[1, 1] + self.vel_std ** 2 / use.sum()
            K = self.P[:, 1] / S
            self.x = self.x + K * (float(np.median(v[use])) - self.x[1])
            self.P = self.P - np.outer(K, self.P[1, :])
        self.prev_h, self.prev_f = h, f
        return self.base_z


def rotation_vector(R):
    """Axis * angle (rad) of the rotation matrix R."""
    a = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2.0 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
