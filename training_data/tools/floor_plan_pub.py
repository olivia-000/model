#!/usr/bin/env python3
"""Building floor plan for rviz (2026-12-03): horizontal slices of the scene's collision triangles
(training_data/stair_usd_scene/collision_tris.npz, the Stair.usdc building) at 1 m above every floor and
landing, plus the outline of every stair tread and landing.

    /go2/floor_plan  visualization_msgs/MarkerArray, frame "world", re-sent every 2 s (late rviz still gets it)
      ns walls    walls / doors / skirting, gray
      ns railing  balusters, orange
      ns props    furniture and fittings, dark gray
      ns stairs   tread and landing outlines, green

Start (host python3 + ROS2 foxy):  python3 floor_plan_pub.py [--tris ../stair_usd_scene/collision_tris.npz]
"""
import argparse
import os

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

LEVELS = (0.0, 2.34, 4.68, 7.02, 9.36)   # floor / landing heights of the 3-floor building (horizontal faces)
SLICE_ABOVE = 1.0


def kind(name):
    if name.startswith("Stair_Flight") or name.startswith("Stair_Landing"):
        return "stairs"
    if "Baluster" in name:
        return "railing"
    if "Wall" in name or "Skirting" in name or name in ("GF_DoorLeaf", "GF_Frame_R", "GF_Frame_Head"):
        return "walls"
    if "Floor" in name or "Ceiling" in name or name in ("Stair_FloorBand", "Stair_Nosing_Alu", "Stair_Nosing_Rubber"):
        return None
    return "props"


def slice_tris(tris, z):
    """Segments where the plane z = const cuts the triangles: (M, 2, 3)."""
    d = tris[:, :, 2] - z
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = (d[:, i] * d[:, j]) < 0
        t = d[cross, i] / (d[cross, i] - d[cross, j])
        p = tris[cross, i] + t[:, None] * (tris[cross, j] - tris[cross, i])
        out.append((np.where(cross)[0], p))
    idx = np.concatenate([o[0] for o in out])
    pts = np.concatenate([o[1] for o in out])
    if len(idx) == 0:
        return np.zeros((0, 2, 3))
    order = np.argsort(idx, kind="stable")
    idx, pts = idx[order], pts[order]
    keep = np.r_[idx[1:] == idx[:-1], False]       # a cut triangle gives exactly two points
    return np.stack([pts[keep], pts[np.r_[False, keep[:-1]]]], axis=1)


def tread_outline(tris):
    """Boundary edges of the near-horizontal faces (edges used by only one of them): (M, 2, 3)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    up = np.abs(n[:, 2]) > 0.95 * np.linalg.norm(n, axis=1)
    t = tris[up]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    key = np.round(e * 1000).astype(np.int64)      # mm grid, so shared edges match exactly
    a, b = key[:, 0], key[:, 1]
    # canonical edge key: endpoints in lexicographic order
    ab = np.concatenate([a, b], 1)
    ba = np.concatenate([b, a], 1)
    a_first = (a[:, 0] < b[:, 0]) | ((a[:, 0] == b[:, 0]) & ((a[:, 1] < b[:, 1]) | ((a[:, 1] == b[:, 1]) & (a[:, 2] <= b[:, 2]))))
    canon = np.where(a_first[:, None], ab, ba)
    _, inv, cnt = np.unique(canon, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def marker(ns, segs, rgba, width):
    m = Marker()
    m.header.frame_id = "world"
    m.ns, m.id, m.type, m.action = ns, 0, Marker.LINE_LIST, Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = width
    m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
    m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in segs.reshape(-1, 3)]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tris", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stair_usd_scene", "collision_tris.npz"))
    args = ap.parse_args()
    d = np.load(args.tris)
    tris, owner, names = d["tris"].astype(np.float64), d["owner"], d["mesh_names"]
    kinds = np.array([kind(str(names[o])) for o in owner], dtype=object)
    segs = {}
    for k in ("walls", "railing", "props"):
        t = tris[kinds == k]
        segs[k] = np.concatenate([slice_tris(t, z + SLICE_ABOVE) for z in LEVELS]) if len(t) else np.zeros((0, 2, 3))
    segs["stairs"] = tread_outline(tris[kinds == "stairs"])
    style = {"walls": ((0.85, 0.85, 0.85, 1.0), 0.04), "railing": ((1.0, 0.6, 0.1, 1.0), 0.03),
             "props": ((0.45, 0.45, 0.45, 1.0), 0.02), "stairs": ((0.2, 0.85, 0.3, 1.0), 0.02)}
    arr = MarkerArray(markers=[marker(k, s, *style[k]) for k, s in segs.items()])
    rclpy.init()
    node = rclpy.create_node("floor_plan_pub")
    pub = node.create_publisher(MarkerArray, "/go2/floor_plan", 1)
    node.get_logger().info(f"{args.tris}: " + ", ".join(f"{k} {len(s)} segments" for k, s in segs.items()) + " -> /go2/floor_plan")
    node.create_timer(2.0, lambda: pub.publish(arr))
    rclpy.spin(node)


if __name__ == "__main__":
    main()
