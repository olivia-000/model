"""3D semantic accumulation (user request 2026-11-11): instead of judging each frame alone, every segmented
pixel is projected into the world with the depth and camera pose of its frame, and votes for its class in a
5 cm voxel map. The map's majority class is projected back into the current frame, so a stair that one frame
calls "wall" keeps its label if earlier frames, seen from elsewhere, called it "stairs".

    /segmentation/raw_s   mono8 ViPlanner IDs (in, Swin-S, raw)       -- --in to change
    /camera/depth_sync    32FC1, 2x2-subsampled, distance to the image plane (in, sim, same stamp as /camera/rgb)
    /camera/pose          geometry_msgs/PoseStamped, world (in, sim, same stamp; camera +X fwd / +Y left / +Z up)
    /segmentation/fused   mono8 ViPlanner IDs (out, same stamp and size as the input segmentation)

Per frame (on the depth grid, i.e. every other pixel): back-project (same pinhole as camera_semantics_lab.
reproject_depth_to_world), drop pixels without depth or farther than --max-range, add one vote per pixel to
its voxel, then relabel each pixel with its voxel's majority class once the voxel has >= --min-votes votes.
Pixels without depth (sky, too far) keep the frame's own label. Votes per voxel are capped at --cap (all of
the voxel's votes are scaled down past it), so the map can still change its mind when the view gets better.
The pose is the simulator's truth here; on the robot it would come from odometry.
View only: ViPlanner does not use /segmentation/fused.
--conf-in TOPIC --conf-thresh C (2026-11-17): the segmentation's per-pixel confidence (mono8, m2f_ros_bridge.py
--conf-out); every pixel still votes, but the map relabels a pixel only where the frame's own confidence is
below C (0..1). Without it the map also overwrote frames that were right wherever Swin-S is consistently wrong
(a wall it nearly always calls "sky"): 1.4-1.8% of the pixels broken, whatever --min-votes / --max-range.
--static-abstain (2026-11-18, the "black blocks" in rviz): "static" is what Mask2Former leaves unlabelled or what
maps to no ViPlanner class, i.e. no opinion. It does not vote, and a pixel the frame calls "static" is relabelled
from the map whatever its confidence. Without it a spot Swin-S never labels kept a "static" majority and stayed
black. 8 min live, both from an empty map: black 5.43 -> 3.14% of the pixels, class error 15.57 -> 14.05%,
broken 0.73 -> 0.59%, fixed 5.28 -> 6.66% (group error 5.55 -> 5.52%).
Start (host python3 + ROS2 foxy):  python3 semantic_voxel_fusion.py [--voxel 0.05] [--hfov 78]
"""
import argparse
import array
import importlib.util
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
_OFF = 1 << 20   # voxel index offset, keys pack three 21-bit indices


class VoxelVotes:
    """Sparse voxel -> per-class vote counts (dict key -> row of a growable array)."""

    def __init__(self, n_classes, cap):
        self.n_classes = n_classes
        self.cap = cap
        self.index = {}
        self.votes = np.zeros((1 << 16, n_classes), dtype=np.float32)
        self.n = 0

    def rows(self, keys):
        """Rows of the (unique) keys, new voxels appended."""
        rows = np.fromiter((self.index.get(k, -1) for k in keys.tolist()), dtype=np.int64, count=len(keys))
        new = np.nonzero(rows < 0)[0]
        if len(new):
            if self.n + len(new) > len(self.votes):
                grown = np.zeros((max(2 * len(self.votes), self.n + len(new)), self.n_classes), dtype=np.float32)
                grown[:self.n] = self.votes[:self.n]
                self.votes = grown
            rows[new] = np.arange(self.n, self.n + len(new))
            self.index.update(zip(keys[new].tolist(), rows[new].tolist()))
            self.n += len(new)
        return rows

    def add(self, rows, hist):
        v = self.votes[rows] + hist
        tot = v.sum(axis=1, keepdims=True)
        v *= np.minimum(1.0, self.cap / np.maximum(tot, 1e-6))
        self.votes[rows] = v


class SemanticVoxelFusion(Node):
    def __init__(self, args):
        super().__init__("semantic_voxel_fusion")
        self.args = args
        self.n_classes = len(vip_meta.VIPLANNER_SEM_META)   # IDs outside it (unknown) do not vote
        self.static_id = [d["name"] for d in vip_meta.VIPLANNER_SEM_META].index("static")
        self.map = VoxelVotes(self.n_classes, args.cap)
        self.segs, self.depths, self.poses, self.confs = {}, {}, {}, {}
        self.pub = self.create_publisher(Image, args.out, 1)
        self.create_subscription(Image, args.in_topic, lambda m: self.on_msg(self.segs, m), 4)
        self.create_subscription(Image, "/camera/depth_sync", lambda m: self.on_msg(self.depths, m), 4)
        self.create_subscription(PoseStamped, "/camera/pose", lambda m: self.on_msg(self.poses, m), 8)
        if args.conf_in:
            self.create_subscription(Image, args.conf_in, lambda m: self.on_msg(self.confs, m), 4)
        self.stat = {"n": 0, "ms": 0.0, "changed": 0.0}
        self.get_logger().info(f"{args.in_topic} + /camera/depth_sync + /camera/pose -> {args.out} "
                               f"(voxel {args.voxel} m, max range {args.max_range} m, min votes {args.min_votes})")

    def on_msg(self, store, msg):
        store[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = msg
        while len(store) > 8:
            store.pop(next(iter(store)))
        # the segmentation comes last (Mask2Former round trip); fuse once all three of a stamp are in
        for k in [k for k in self.segs if k in self.depths and k in self.poses
                  and (not self.args.conf_in or k in self.confs)]:
            self.fuse(self.segs.pop(k), self.depths.pop(k), self.poses.pop(k), self.confs.pop(k, None))

    def fuse(self, seg, dmsg, pmsg, cmsg=None):
        t0 = time.time()
        a = self.args
        H, W = seg.height, seg.width
        ids = np.frombuffer(seg.data, dtype=np.uint8).reshape(H, seg.step)[:, :W]
        h, w = dmsg.height, dmsg.width
        depth = np.frombuffer(dmsg.data, dtype=np.float32).reshape(h, dmsg.step // 4)[:, :w]
        if (h, w) != ((H + 1) // 2, (W + 1) // 2):
            self.get_logger().warn(f"depth {w}x{h} does not match segmentation {W}x{H} / 2", throttle_duration_sec=10.0)
            return
        ids_sub = ids[::2, ::2]

        # back-project on the depth grid with full-resolution pixel coordinates (u = 2j, v = 2i)
        fx = W / (2 * np.tan(np.radians(a.hfov) / 2))
        us, vs = np.meshgrid(np.arange(w, dtype=np.float32) * 2, np.arange(h, dtype=np.float32) * 2)
        ok = np.isfinite(depth) & (depth > 0.05) & (depth < a.max_range) & (ids_sub < self.n_classes)
        d = depth[ok]
        p_cam = np.stack([d, -(us[ok] - W / 2.0) * d / fx, -(vs[ok] - H / 2.0) * d / fx], axis=-1)
        q = pmsg.pose.orientation
        qv = np.array([q.x, q.y, q.z], dtype=np.float32)
        t = 2 * np.cross(qv, p_cam)
        p = p_cam + q.w * t + np.cross(qv, t)
        p += np.array([pmsg.pose.position.x, pmsg.pose.position.y, pmsg.pose.position.z], dtype=np.float32)

        vi = np.floor(p / a.voxel).astype(np.int64) + _OFF
        keys = (vi[:, 0] << 42) | (vi[:, 1] << 21) | vi[:, 2]
        cls = ids_sub[ok].astype(np.int64)
        ukeys, inv = np.unique(keys, return_inverse=True)
        hist = np.bincount(inv * self.map.n_classes + cls, minlength=len(ukeys) * self.map.n_classes)
        hist = hist.reshape(len(ukeys), self.map.n_classes).astype(np.float32)
        if a.static_abstain:   # "static" = no label from Mask2Former: no vote
            hist[:, self.static_id] = 0.0
        rows = self.map.rows(ukeys)
        self.map.add(rows, hist)

        votes = self.map.votes[rows]
        major = votes.argmax(axis=1).astype(np.uint8)
        enough = votes.sum(axis=1) >= a.min_votes
        fused_sub = ids_sub.copy()
        if cmsg is not None:   # only where the frame itself is unsure
            conf_sub = np.frombuffer(cmsg.data, dtype=np.uint8).reshape(H, cmsg.step)[:, :W][::2, ::2]
            unsure = conf_sub[ok] < 255.0 * a.conf_thresh
            if a.static_abstain:
                unsure |= ids_sub[ok] == self.static_id
            enough_px = enough[inv] & unsure
        else:
            enough_px = enough[inv]
        fused_sub[ok] = np.where(enough_px, major[inv], ids_sub[ok])

        # back to full resolution: keep the frame's own pixels where the map agrees, 2x2 blocks where it does not
        changed = fused_sub != ids_sub
        block = np.repeat(np.repeat(changed, 2, axis=0), 2, axis=1)[:H, :W]
        full = np.repeat(np.repeat(fused_sub, 2, axis=0), 2, axis=1)[:H, :W]
        out_ids = np.ascontiguousarray(np.where(block, full, ids))

        out = Image()
        out.header = seg.header
        out.height, out.width, out.encoding, out.is_bigendian, out.step = H, W, "mono8", 0, W
        out.data = array.array("B", out_ids.tobytes())
        self.pub.publish(out)

        s = self.stat
        s["n"] += 1
        s["ms"] += (time.time() - t0) * 1000.0
        s["changed"] += float(changed.mean())
        if s["n"] % 50 == 0:
            self.get_logger().info(f"{s['n']} frames, {self.map.n} voxels, mean {s['ms'] / s['n']:.0f} ms, "
                                   f"relabelled {100 * s['changed'] / s['n']:.1f}% of pixels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_topic", default="/segmentation/raw_s", help="segmentation to accumulate")
    ap.add_argument("--out", default="/segmentation/fused")
    ap.add_argument("--voxel", type=float, default=0.05, help="voxel size (m)")
    ap.add_argument("--hfov", type=float, default=78.0, help="camera horizontal FOV (deg); growin 78, go2/leo 87")
    ap.add_argument("--max-range", type=float, default=6.0, help="ignore pixels farther than this (m)")
    ap.add_argument("--min-votes", type=float, default=3.0, help="votes before a voxel overrides the frame")
    ap.add_argument("--cap", type=float, default=60.0, help="max votes per voxel (older votes fade past it)")
    ap.add_argument("--conf-in", default=None, help="per-pixel confidence of the segmentation (mono8)")
    ap.add_argument("--conf-thresh", type=float, default=0.8, help="--conf-in: relabel only pixels below this")
    ap.add_argument("--static-abstain", action="store_true",
                    help='"static" (unlabelled) pixels do not vote and are always relabelled from the map')
    args = ap.parse_args()
    rclpy.init()
    node = SemanticVoxelFusion(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
