#!/usr/bin/env python3
"""Record scene_perception_node.py's inputs for offline analysis (2026-12-04, user: "先錄資料做離線分析").

One compressed npz per frame, written once every topic of that stamp is in:
    sem       (H, W) uint8    /segmentation/filtered  ViPlanner class IDs (what the node sees)
    gt        (H, W) uint8    /segmentation/gt        ground-truth class IDs (sim) -- Mask2Former errors apart
    depth     (h, w) float32  /camera/depth_sync      2x2-subsampled distance to the image plane
    pose_odom (7,)            /camera/pose_odom       camera x y z qw qx qy qz, leg odometry
    pose_true (7,)            /camera/pose            the same from the sim -- odometry drift apart
    state     str (JSON)      /perception/robot_state the robot state the node got
    stairs    str (JSON)      /perception/stairs      the node's answer for that frame ("" if none came)

    out  <out>/ep<episode>_<sec>_<nanosec>.npz

Start (host python3 + ROS2 foxy):  python3 record_scene_percep.py --out ../scene_percep_rec/<name>
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = never)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("record_scene_percep")
    kinds = ("sem", "gt", "depth", "pose_odom", "pose_true", "state")
    cache = {k: {} for k in kinds + ("stairs",)}
    n = {"saved": 0}

    def img(m, dtype):
        a = np.frombuffer(m.data, dtype)
        return a.reshape(m.height, m.step // np.dtype(dtype).itemsize)[:, :m.width].copy()

    def pose(m):
        p, q = m.pose.position, m.pose.orientation
        return np.array([p.x, p.y, p.z, q.w, q.x, q.y, q.z])

    def save(k):
        d = {c: cache[c].pop(k) for c in kinds}
        st = json.loads(d["state"])
        stairs = cache["stairs"].pop(k, "")
        np.savez_compressed(os.path.join(args.out, f"ep{st['episode']:03d}_{k[0]}_{k[1]:09d}.npz"),
                            sem=img(d["sem"], np.uint8), gt=img(d["gt"], np.uint8), depth=img(d["depth"], np.float32),
                            pose_odom=pose(d["pose_odom"]), pose_true=pose(d["pose_true"]), state=d["state"], stairs=stairs)
        n["saved"] += 1
        if n["saved"] % 200 == 0:
            node.get_logger().info(f"{n['saved']} frames -> {args.out}")
        if args.max_frames and n["saved"] >= args.max_frames:
            raise SystemExit

    def on(kind):
        def cb(msg):
            if kind in ("state", "stairs"):
                d = json.loads(msg.data)
                k = (int(d["stamp"][0]), int(d["stamp"][1]))
                cache[kind][k] = msg.data
            else:
                k = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
                cache[kind][k] = msg
            for c in cache.values():
                while len(c) > 8:
                    c.pop(next(iter(c)))
            # the node's answer comes after the state; give it a frame to arrive, then save the older stamp
            ready = [kk for kk in list(cache["state"]) if all(kk in cache[c] for c in kinds)]
            for kk in ready:
                if kk in cache["stairs"] or len(cache["state"]) > 1 and kk != list(cache["state"])[-1]:
                    save(kk)
        return cb

    node.create_subscription(Image, "/segmentation/filtered", on("sem"), 4)
    node.create_subscription(Image, "/segmentation/gt", on("gt"), 4)
    node.create_subscription(Image, "/camera/depth_sync", on("depth"), 4)
    node.create_subscription(PoseStamped, "/camera/pose_odom", on("pose_odom"), 4)
    node.create_subscription(PoseStamped, "/camera/pose", on("pose_true"), 4)
    node.create_subscription(String, "/perception/robot_state", on("state"), 4)
    node.create_subscription(String, "/perception/stairs", on("stairs"), 4)
    node.get_logger().info(f"recording -> {args.out}")
    try:
        rclpy.spin(node)
    except SystemExit:
        pass


if __name__ == "__main__":
    main()
