#!/usr/bin/env python3
"""Scene perception for navigation without the scene's AABBs (user 2026-12-04: "導航不用 aabb", a separate
program over ROS topics). Its own process, so the 26 ms stair map / height grid never hold up the 50 Hz
control loop; on the real robot the same node runs on the AGX Orin.

    in   /segmentation/filtered  sensor_msgs/Image mono8   ViPlanner class IDs (Mask2Former + traversability policy)
         /camera/depth_sync      sensor_msgs/Image 32FC1   2x2-subsampled distance to the image plane, same stamp
         /camera/pose_odom       geometry_msgs/PoseStamped camera pose from leg odometry + IMU (camera axes +X fwd,
                                                           +Y left, +Z up), same stamp
         /perception/robot_state std_msgs/String JSON      viplanner_control, once per frame, same stamp:
                                 {stamp, episode, t, xy, yaw, pitch, feet_z, climbing, descend, hfov}
    out  /perception/stairs      std_msgs/String JSON      {stamp, episode, sub_goal, state, target, summary,
                                                           last_obs, ms}: stair_map.StairMap's walk through the
                                                           flights it has seen (GUIDANCE=perception)
         /perception/height      sensor_msgs/Image 32FC1   robot-centred height grid (NaN = not seen lately), same
                                                           layout as /elevation/height: frame_id "world;cx;cy;res",
                                                           cell (r, c) -> x = cx + ((H-1)/2 - r) res, y = cy + ((W-1)/2 - c) res

The map and the walk stay in one place (here): StairMap's merge depends on which flight is being walked,
and the walk marks flights walked. The heights are kept in a world (odometry) grid; a cell holds the highest
point of the last frame that saw it and is forgotten keep_s after that, so leg odometry drift only bends what
was seen recently. hazards_from_grid / nearest_hazard turn /perception/height into walls and drops (as
nav_ros_io does for /elevation/height); viplanner_control imports them.

Start (host python3 + ROS2 foxy):  python3 scene_perception_node.py
"""
import argparse
import importlib.util
import json
import os
import time
import warnings

import numpy as np

from camera_semantics_lab import reproject_depth_to_world
from stair_map import STAIRS_COLOR, StairMap, detect_flights

_HERE = os.path.dirname(os.path.abspath(__file__))

STEP_MAX = 0.28           # m, height difference to a neighbour that makes a cell a hazard (a riser is 0.15-0.18)
HAZARD_NB_CELLS = 2       # neighbours within 0.1 m at 0.05 m cells
HAZARD_RADIUS = 1.5       # m, nearest_hazard search radius


def stairs_class_id():
    spec = importlib.util.spec_from_file_location(
        "viplanner_sem_meta", os.path.join(_HERE, "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
    meta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meta)
    return next(i for i, d in enumerate(meta.VIPLANNER_SEM_META) if d["name"] == "stairs")


class HeightGrid:
    """World (odometry) frame height grid: per cell the highest point of the last frame that saw it."""

    def __init__(self, cell=0.05, size=60.0):
        self.cell, self.n = cell, int(round(size / cell))
        self.z = np.full((self.n, self.n), np.nan, np.float32)
        self.t = np.full((self.n, self.n), -np.inf)
        self.origin = None

    def reset(self, xy):
        self.z[:] = np.nan
        self.t[:] = -np.inf
        self.origin = np.asarray(xy, np.float64) - 0.5 * self.n * self.cell

    def insert(self, pts, t):
        ij = np.floor((pts[:, :2] - self.origin) / self.cell).astype(np.int64)
        ok = np.all((ij >= 0) & (ij < self.n), axis=1)
        if not ok.any():
            return
        key = ij[ok, 0] * self.n + ij[ok, 1]
        z = pts[ok, 2].astype(np.float32)
        order = np.argsort(key, kind="stable")
        key, z = key[order], z[order]
        first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
        zmax = np.maximum.reduceat(z, first)
        flat_z, flat_t = self.z.reshape(-1), self.t.reshape(-1)
        flat_z[key[first]] = zmax
        flat_t[key[first]] = t

    def window(self, xy, t, radius, keep_s):
        """(H, W) heights around xy in the /elevation/height layout, and its centre (cx, cy)."""
        k = int(round(radius / self.cell))
        c = np.floor((np.asarray(xy) - self.origin) / self.cell).astype(np.int64)
        out = np.full((2 * k + 1, 2 * k + 1), np.nan, np.float32)
        i0, i1 = max(c[0] - k, 0), min(c[0] + k + 1, self.n)
        j0, j1 = max(c[1] - k, 0), min(c[1] + k + 1, self.n)
        if i0 < i1 and j0 < j1:
            z = self.z[i0:i1, j0:j1].copy()
            z[self.t[i0:i1, j0:j1] < t - keep_s] = np.nan
            out[i0 - (c[0] - k):i1 - (c[0] - k), j0 - (c[1] - k):j1 - (c[1] - k)] = z
        centre = self.origin + (c + 0.5) * self.cell
        # rows along +x / cols along +y here; /elevation/height has row 0 at +x and col 0 at +y
        return out[::-1, ::-1].copy(), float(centre[0]), float(centre[1])


def hazards_from_grid(h, cx, cy, res):
    """Cells with a neighbour within HAZARD_NB_CELLS more than STEP_MAX higher (wall, obstacle) or lower (a
    drop: a flight's open side, a landing edge) -> dict xy (N, 2), h (N,), drop (N,) bool."""
    k = HAZARD_NB_CELLS
    pad = np.pad(h, k, mode="constant", constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (2 * k + 1, 2 * k + 1))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN windows (cells not seen)
        hi = np.nanmax(win, axis=(2, 3))
        lo = np.nanmin(win, axis=(2, 3))
        rise, drop = hi - h, h - lo
        hazard = np.isfinite(h) & ((rise > STEP_MAX) | (drop > STEP_MAX))
    r, c = np.nonzero(hazard)
    xy = np.stack([cx + ((h.shape[0] - 1) / 2.0 - r) * res, cy + ((h.shape[1] - 1) / 2.0 - c) * res], 1)
    return {"xy": xy, "h": h[r, c], "drop": drop[r, c] > STEP_MAX}


def nearest_hazard(haz, x, y, z_ground):
    """As viplanner_control's _nearest_wall: (dist, dx, dy, box, is_drop), (dx, dy) pointing away from the
    hazard, box = xy extent of the hazard cells within 0.5 m of the nearest one; (1e9, 0, 0, None, False)
    when there is none within HAZARD_RADIUS."""
    none = (1e9, 0.0, 0.0, None, False)
    if haz is None or not len(haz["xy"]):
        return none
    xy = haz["xy"]
    keep = haz["h"] < z_ground + 1.5       # not what is far overhead (the next floor seen from below)
    d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    keep &= d < HAZARD_RADIUS
    if not keep.any():
        return none
    i = np.flatnonzero(keep)[np.argmin(d[keep])]
    near = keep & (np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]) < 0.5)
    box = (float(xy[near, 0].min()), float(xy[near, 0].max()), float(xy[near, 1].min()), float(xy[near, 1].max()))
    is_drop = bool(haz["drop"][i]) and abs(float(haz["h"][i]) - z_ground) < STEP_MAX
    return float(d[i]), float(x - xy[i, 0]), float(y - xy[i, 1]), box, is_drop


def front_clear(depth):
    """20th percentile depth of the image centre (as viplanner_control's perception block)."""
    h, w = depth.shape
    p = depth[h // 3: 2 * h // 3, 2 * w // 5: 3 * w // 5]
    p = p[np.isfinite(p) & (p > 0)]
    return float(np.percentile(p, 20)) if p.size else float("inf")


def frame_points(ids, depth, cam_pos, cam_quat_wxyz, hfov):
    """Class IDs resampled to the depth image and its world points (H, W, 3)."""
    ids = ids[np.arange(depth.shape[0]) * ids.shape[0] // depth.shape[0]][:, np.arange(depth.shape[1]) * ids.shape[1] // depth.shape[1]]
    w, x, y, z = cam_quat_wxyz
    xyz = reproject_depth_to_world(np.where(np.isfinite(depth) & (depth > 0), depth, np.inf), cam_pos, (x, y, z, w), hfov)
    return ids, xyz.astype(np.float64)


def level_room(grid, xy, d, feet_z, fwd=0.4, step=0.05, max_m=3.0, tol=0.12):
    """Level floor (within tol of feet_z) from xy: to the left and right of the point fwd ahead along d, and
    ahead along d, in m -- up to the first seen cell higher / lower (railing, wall, a drop). Cells never seen are
    passed over (the camera does not see the ground 0.5 m around the feet); with none of those to the side the side
    counts as open (max_m: at the top of flight 1 the landing beside the rail had never been in view, the wall on the
    other side had), ahead it ends at the last level cell seen."""
    if grid.origin is None:
        return 0.0, 0.0, 0.0
    d = np.asarray(d, np.float64)
    n = np.array([-d[1], d[0]])

    def run(o, u, open_if_unseen):
        k = np.arange(1, int(max_m / step) + 1)
        ij = np.floor((o + np.outer(k * step, u) - grid.origin) / grid.cell).astype(np.int64)
        inside = np.all((ij >= 0) & (ij < grid.n), axis=1)
        z = np.full(len(k), np.nan, np.float32)
        z[inside] = grid.z[ij[inside, 0], ij[inside, 1]]
        seen = np.isfinite(z)
        bad = seen & (np.abs(z - feet_z) >= tol)
        if bad.any():
            return float(step * (np.argmax(bad) + 1))
        if open_if_unseen:
            return float(max_m)
        level = np.flatnonzero(seen)
        return float(step * (level[-1] + 1)) if len(level) else 0.0

    o = np.asarray(xy, np.float64) + fwd * d
    return run(o, n, True), run(o, -n, True), run(np.asarray(xy, np.float64), d, False)


def stairs_step(smap, ids, xyz, depth, st, stairs_id, grid=None):
    """One frame of the stair map: -> (sub_goal or None, state). st = the robot state message (dict); with the
    height grid it predicts the next flight at the top of one (StairMap NEXT_*)."""
    color = np.zeros(ids.shape + (3,), np.uint8)
    color[ids == stairs_id] = STAIRS_COLOR
    smap.track_level(st["pitch"])
    if st["climbing"]:
        return smap.update(color, xyz, st["xy"], st["yaw"], st["feet_z"], pitch_up=st["pitch"],
                           front_clear=front_clear(depth), descend=st["descend"],
                           room_fn=None if grid is None else (lambda xy, d, z: level_room(grid, xy, d, z)))
    # keep mapping the flights seen on the way (the walk itself only while climbing)
    smap._integrate(detect_flights(color, xyz, np.asarray(st["xy"], np.float64), st["feet_z"]))
    return None, "same_level"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", default="/segmentation/filtered", help="ViPlanner class-ID image topic")
    ap.add_argument("--cell", type=float, default=0.05, help="height grid cell (m)")
    ap.add_argument("--radius", type=float, default=3.0, help="half size of the published height window (m)")
    ap.add_argument("--keep-s", type=float, default=5.0, help="forget a cell this long (sim s) after it was last seen")
    ap.add_argument("--above-cam", type=float, default=0.5, help="drop points this far above the camera (ceilings)")
    ap.add_argument("--below-feet", type=float, default=1.5, help="drop points this far below the feet")
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    stairs_id = stairs_class_id()
    smap, grid = StairMap(), HeightGrid(cell=args.cell)
    rclpy.init()
    node = rclpy.create_node("scene_perception")
    pub_stairs = node.create_publisher(String, "/perception/stairs", 5)
    pub_height = node.create_publisher(Image, "/perception/height", 1)
    cache = {"sem": {}, "depth": {}, "pose": {}, "state": {}}
    run = {"episode": None, "n": 0, "ms": 0.0}

    def key(stamp):
        return (int(stamp.sec), int(stamp.nanosec)) if hasattr(stamp, "sec") else (int(stamp[0]), int(stamp[1]))

    def process(k):
        t0 = time.perf_counter()
        sm, dm, pm, st = (cache[c].pop(k) for c in ("sem", "depth", "pose", "state"))
        depth = np.frombuffer(dm.data, np.float32).reshape(dm.height, dm.step // 4)[:, :dm.width]
        ids = np.frombuffer(sm.data, np.uint8).reshape(sm.height, sm.step)[:, :sm.width]
        p, q = pm.pose.position, pm.pose.orientation
        ids, xyz = frame_points(ids, depth, (p.x, p.y, p.z), (q.w, q.x, q.y, q.z), st["hfov"])
        stale = st["episode"] != run["episode"]
        if stale:
            smap.reset()
            grid.reset(st["xy"])
            run["episode"] = st["episode"]
            # an episode's first frame: its depth is the render before the reset (median 2.2 m or inf vs 1.15 m
            # the next frame in every recorded episode, 2026-12-08); put at the new pose it made a 0.5-0.9 m
            # high block over flight 1's first steps, a hazard the robot steered left from (user: "它一上樓梯就開始往左偏")
            sub, state = None, "look"
        else:
            sub, state = stairs_step(smap, ids, xyz, depth, st, stairs_id, grid)
            pts = xyz[::2, ::2].reshape(-1, 3)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            pts = pts[(pts[:, 2] < p.z + args.above_cam) & (pts[:, 2] > st["feet_z"] - args.below_feet)]
            grid.insert(pts, st["t"])
        win, cx, cy = grid.window(st["xy"], st["t"], args.radius, args.keep_s)
        ms = 1000.0 * (time.perf_counter() - t0)
        run["n"] += 1
        run["ms"] += ms
        out = String()
        out.data = json.dumps({"stamp": list(k), "episode": st["episode"],
                               "sub_goal": None if sub is None else [float(sub[0]), float(sub[1])],
                               "state": state, "target": smap.target, "summary": smap.summary(),
                               "last_obs": smap.last_obs, "ms": round(ms, 1)})
        pub_stairs.publish(out)
        img = Image()
        img.header.stamp = sm.header.stamp
        img.header.frame_id = f"world;{cx:.4f};{cy:.4f};{args.cell}"
        img.height, img.width, img.encoding, img.is_bigendian = win.shape[0], win.shape[1], "32FC1", 0
        img.step = win.shape[1] * 4
        img.data = win.tobytes()
        pub_height.publish(img)
        if run["n"] % 100 == 0:
            node.get_logger().info(f"{run['n']} frames, mean {run['ms'] / run['n']:.1f} ms | {state} | map: {smap.summary()}")

    def on(kind):
        def cb(msg):
            if kind == "state":
                d = json.loads(msg.data)
                k = key(d["stamp"])
                cache["state"][k] = d
            else:
                k = key(msg.header.stamp)
                cache[kind][k] = msg
            for c in cache.values():          # keep the last few frames only
                while len(c) > 6:
                    c.pop(next(iter(c)))
            if all(k in cache[c] for c in cache):
                process(k)
        return cb

    node.create_subscription(Image, args.sem, on("sem"), 4)
    node.create_subscription(Image, "/camera/depth_sync", on("depth"), 4)
    node.create_subscription(PoseStamped, "/camera/pose_odom", on("pose"), 4)
    node.create_subscription(String, "/perception/robot_state", on("state"), 4)
    node.get_logger().info(f"{args.sem} + /camera/depth_sync + /camera/pose_odom + /perception/robot_state "
                           f"-> /perception/stairs + /perception/height (stairs id {stairs_id})")
    rclpy.spin(node)


if __name__ == "__main__":
    main()
