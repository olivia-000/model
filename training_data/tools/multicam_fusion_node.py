"""Online 4-camera 3D semantic fusion for ViPlanner (user request 2026-11-17; same fusion as the training set,
build_multicam_dataset.py, through multicam_fusion.py).

    /multicam/rgb          sensor_msgs/Image rgb8: front, front_bottom, left_bottom, right_bottom stacked top to
                           bottom -- one message = one batch (in, sim, MULTICAM=1 M2F=ros). header.frame_id carries
                           the layout, "multicam:front=640x400@90,front_bottom=640x360@69.4,..." (W x H @ HFOV deg;
                           cam_front D457 colour, the others D435 colour, user 2026-11-17)
    /multicam/depth        32FC1, the four depths 2x2-subsampled, same order and layout (in, same stamp)
    /multicam/poses        geometry_msgs/PoseArray, world, image-time camera poses (+X fwd / +Y left / +Z up), same order
    /multicam/fused_depth  32FC1, cam_front's size: the whole depth from the voxel map, cam_front's FOV (out, same stamp)
    /multicam/fused_ids    mono8, cam_front's size, ViPlanner class IDs (out, same stamp) -> semantic_traversability_filter.py
                           --in /multicam/fused_ids -> /segmentation/filtered -> ViPlanner
    /tf                    world -> dog_front_camera (+X fwd / +Y left / +Z up), the fusion's own cam_front pose of each
                           frame, so rviz can follow the dog (user 2026-11-17: "點雲要用狗的視角")
    /multicam/fused_cloud  sensor_msgs/PointCloud2 xyz, world: the local voxel map (mean point per voxel seen >= --min-weight
                           times), every --cloud-every frames (out, for rviz; user 2026-11-17: plain point cloud, no classes)

Per frame, in parallel: the four images go to the Mask2Former worker as ONE batch request (GPU) while the CPU
fuses the geometry and renders cam_front's depth plus the voxel behind each pixel; once the classes are back
they are voted (front_bottom: geometry only, see build_multicam_dataset.py) and looked up. Semantics: cam_front's
own class where it measured depth, the map's class elsewhere. The map is local: voxels farther than --keep m
from the robot are dropped, and it starts over when cam_front jumps more than 1.5 m (episode reset).
--instant (user request 2026-11-18: the fusion must not lean on odometry): the four cameras of ONE instant only,
no memory. The map is cleared every frame and built in cam_front's own frame from the cameras' poses relative
to cam_front (fixed on the body, so the odometry's value does not enter; /multicam/poses is still read for
that and for the rviz /tf). /multicam/fused_cloud is then in "dog_front_camera". Run it with --min-weight 1
(one frame gives far voxels a single point).
fused_depth keeps cam_front's own measured depth wherever it has one and takes the map's render only where it has
none (2026-11-18: the render alone cracked -- splat gaps on walls seen at an angle, holes within 1 m, step edges
off by a step; holes 0.04-2 % of the pixels the camera did measure, > 5 cm off on 6-8 %). --render-all-depth = old.
The render itself (2026-11-18, 12 captured frames, render vs cam_front's measured depth, --instant): holes 13.4 % /
> 5 cm off 11.4 % with the old 5 cm voxels and splats capped at 4 px; --max-radius 12 --fill 2: 0.44 / 11.9 %;
plus --voxel 0.02: 0.17 / 5.5 % (geometry 17 ms instead of 8, still hidden behind the 52 ms segmentation).
Start (host python3 + ROS2 foxy), with an fp16 Swin-S worker in batch mode on --port:
  conda run -n mask2former_env python m2f_worker.py --model facebook/mask2former-swin-small-coco-panoptic --port 8771 --fp16
  python3 multicam_fusion_node.py [--port 8771]
"""
import argparse
import array
import importlib.util
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, TransformStamped
from tf2_ros import TransformBroadcaster
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from multicam_fusion import NO_CLASS, SemanticVoxelMap, backproject, quat_rotate  # noqa: E402
from build_multicam_dataset import CAMS, segment_batch  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
def quat_mul(a, b):
    """Hamilton product of two xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], dtype=np.float32)


def parse_layout(frame_id, n, height, width, hfov):
    """[(name, W, H, hfov)] from the stack's frame_id; equal split at --hfov if it carries none."""
    if frame_id.startswith("multicam:"):
        out = []
        for item in frame_id[len("multicam:"):].split(","):
            name, rest = item.split("=")
            wh, hf = rest.split("@")
            w, h = wh.split("x")
            out.append((name, int(w), int(h), float(hf)))
        return out
    return [(c, width, height // n, hfov) for c in CAMS]


class MulticamFusionNode(Node):
    def __init__(self, args):
        super().__init__("multicam_fusion")
        self.args = args
        self.weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(","))}
        self.vmap = SemanticVoxelMap(args.voxel, len(vip_meta.VIPLANNER_SEM_META), args.cap)
        self.conn = socket.create_connection(("127.0.0.1", args.port), timeout=60.0)
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.pool = ThreadPoolExecutor(1)
        self.rgbs, self.depths, self.poses = {}, {}, {}
        self.last_front = None
        self.pub_depth = self.create_publisher(Image, "/multicam/fused_depth", 1)
        self.pub_ids = self.create_publisher(Image, "/multicam/fused_ids", 1)
        self.pub_cloud = self.create_publisher(PointCloud2, "/multicam/fused_cloud", 1)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Image, "/multicam/rgb", lambda m: self.on_msg(self.rgbs, m), 2)
        self.create_subscription(Image, "/multicam/depth", lambda m: self.on_msg(self.depths, m), 2)
        self.create_subscription(PoseArray, "/multicam/poses", lambda m: self.on_msg(self.poses, m), 4)
        self.stat = {"n": 0, "total": 0.0, "seg": 0.0, "geo": 0.0}
        self.get_logger().info(f"/multicam/rgb + depth + poses -> /multicam/fused_depth + fused_ids "
                               f"(worker port {args.port}, voxel {args.voxel} m, keep {args.keep} m, weights {args.weights})")

    def on_msg(self, store, msg):
        store[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = msg
        while len(store) > 4:
            store.pop(next(iter(store)))
        for k in [k for k in self.rgbs if k in self.depths and k in self.poses]:
            self.fuse(self.rgbs.pop(k), self.depths.pop(k), self.poses.pop(k))

    def fuse(self, rmsg, dmsg, pmsg):
        t0 = time.time()
        a = self.args
        layout = parse_layout(rmsg.header.frame_id, len(CAMS), rmsg.height, rmsg.width, a.hfov)
        rgb_flat = np.frombuffer(rmsg.data, dtype=np.uint8).reshape(rmsg.height, rmsg.step)
        dep_flat = np.frombuffer(dmsg.data, dtype=np.float32).reshape(dmsg.height, dmsg.step // 4)
        rgbs, depths, r0, d0 = [], [], 0, 0
        for _, w, h, _ in layout:
            rgbs.append(rgb_flat[r0:r0 + h, :w * 3].reshape(h, w, 3))
            depths.append(dep_flat[d0:d0 + (h + 1) // 2, :(w + 1) // 2])
            r0, d0 = r0 + h, d0 + (h + 1) // 2
        seg = self.pool.submit(lambda: (time.time(), segment_batch(self.conn, rgbs), time.time()))

        poses = [(np.array([p.position.x, p.position.y, p.position.z], dtype=np.float32),
                  np.array([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w], dtype=np.float32))
                 for p in pmsg.poses]
        f_pos, f_q = poses[0]
        if a.instant:   # relative to cam_front: only the cameras' fixed mounting is left
            f_inv = np.array([-f_q[0], -f_q[1], -f_q[2], f_q[3]], dtype=np.float32)
            poses = [(quat_rotate(f_inv, p - f_pos).astype(np.float32), quat_mul(f_inv, q)) for p, q in poses]
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = rmsg.header.stamp, "world", "dog_front_camera"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, f_pos)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = map(float, f_q)
        self.tf.sendTransform(t)
        if a.instant:
            self.vmap.reset()   # no memory: this instant's four cameras only
        elif self.last_front is None or np.linalg.norm(f_pos - self.last_front) > 1.5:
            self.vmap.reset()   # first frame or episode reset (teleport)
        elif self.stat["n"] % 20 == 0:
            self.vmap.crop(f_pos, a.keep)
        self.last_front = f_pos

        # geometry while the GPU segments (the subsampled depth with full-resolution intrinsics: backproject
        # takes fx from the image width, so half the width at the same FOV is the same ray as every other column)
        handles = []
        for c, (_, _, _, hf) in enumerate(layout):
            pts, mask = backproject(depths[c], None, poses[c][0], poses[c][1], hf, stride=1)
            handles.append((self.vmap.integrate_geometry(pts), mask))
        _, W, H, f_hfov = layout[0]
        r_pos, r_q = poses[0]   # = f_pos, f_q; identity with --instant
        depth, rows = self.vmap.render_rows(r_pos, r_q, W, H, f_hfov, max_range=a.max_range, min_weight=a.min_weight,
                                            max_radius=a.max_radius, fill=a.fill)
        t_geo = time.time()

        ts, ids_all, te = seg.result()
        for c, (name, _, _, _) in enumerate(layout):
            hd, mask = handles[c]
            if hd is not None and self.weights.get(name, 1.0) > 0:
                self.vmap.add_votes(hd, ids_all[c][::2, ::2][mask], self.weights[name])
        front_ids = ids_all[0]
        fused = np.where(rows < 0, front_ids, self.vmap.classes(rows))
        fused = np.where(fused == NO_CLASS, front_ids, fused)
        front_valid = np.repeat(np.repeat(np.isfinite(depths[0]), 2, axis=0), 2, axis=1)[:H, :W]
        ids = np.ascontiguousarray(np.where(front_valid, front_ids, fused).astype(np.uint8))
        if not a.render_all_depth:   # measured depth where cam_front has it, the map's render only in its gaps
            front_depth = np.repeat(np.repeat(depths[0], 2, axis=0), 2, axis=1)[:H, :W]
            depth = np.where(front_valid, front_depth, depth).astype(np.float32)

        for pub, img, enc, bpp in ((self.pub_depth, np.ascontiguousarray(depth), "32FC1", 4), (self.pub_ids, ids, "mono8", 1)):
            out = Image()
            out.header.stamp, out.header.frame_id = rmsg.header.stamp, "go2_camera"
            out.height, out.width, out.encoding, out.is_bigendian, out.step = H, W, enc, 0, W * bpp
            out.data = array.array("B", img.tobytes())
            pub.publish(out)
        if self.stat["n"] % a.cloud_every == 0:
            self.publish_cloud(rmsg.header.stamp)

        s = self.stat
        s["n"] += 1
        s["total"] += time.time() - t0
        s["seg"] += te - ts
        s["geo"] += t_geo - t0
        if s["n"] % 50 == 0:
            k = 1000.0 / s["n"]
            self.get_logger().info(f"{s['n']} frames, {self.vmap.n} voxels: total {s['total'] * k:.0f} ms "
                                   f"(segmentation batch {s['seg'] * k:.0f} ms in parallel with geometry {s['geo'] * k:.0f} ms)")


    def publish_cloud(self, stamp):
        """Plain xyz cloud of the local voxel map (mean point per voxel seen >= --min-weight times)."""
        m = self.vmap
        pts = np.ascontiguousarray(m.xyz[np.nonzero(m.w[:m.n] >= self.args.min_weight)[0]], dtype=np.float32)
        msg = PointCloud2()
        msg.header.stamp, msg.header.frame_id = stamp, "dog_front_camera" if self.args.instant else "world"
        msg.height, msg.width = 1, len(pts)
        msg.fields = [PointField(name=nm, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                      for k, nm in enumerate(("x", "y", "z"))]
        msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 12, 12 * len(pts), True
        msg.data = array.array("B", pts.tobytes())
        self.pub_cloud.publish(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771, help="Mask2Former worker in batch mode (Swin-S --fp16)")
    ap.add_argument("--hfov", type=float, default=87.0, help="only if /multicam/rgb carries no layout in frame_id")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--cap", type=float, default=60.0)
    ap.add_argument("--min-weight", type=float, default=2.0)
    ap.add_argument("--max-range", type=float, default=6.0, help="cam_front's xacro max depth")
    ap.add_argument("--cloud-every", type=int, default=5, help="publish /multicam/fused_cloud every N frames")
    ap.add_argument("--keep", type=float, default=8.0, help="drop voxels farther than this from the robot (m)")
    ap.add_argument("--weights", default="front=1,front_bottom=0,left_bottom=1,right_bottom=1",
                    help="class-vote weight per camera; 0 = geometry only (same default as the training set)")
    ap.add_argument("--max-radius", type=int, default=4, help="largest splat radius (px at half resolution)")
    ap.add_argument("--fill", type=int, default=0, help="crack-closing passes on the render (multicam_fusion.render_rows)")
    ap.add_argument("--render-all-depth", action="store_true",
                    help="fused_depth = the map's render everywhere (before 2026-11-18), not cam_front's depth where measured")
    ap.add_argument("--instant", action="store_true",
                    help="fuse the four cameras of the current instant only (no memory, no odometry)")
    args = ap.parse_args()
    rclpy.init()
    node = MulticamFusionNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
