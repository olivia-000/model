"""ROS2 side of the Mask2Former pipeline: /camera/rgb -> m2f_worker.py -> /segmentation/raw.

Runs with the host's system python3 + ROS2 foxy (source /opt/ros/foxy/setup.bash); the model itself
stays in the `mask2former_env` worker, reached over a local TCP socket. The output keeps the input's
header (stamp + frame_id) so the subscriber can match a segmentation to the frame it came from.
    /camera/rgb         sensor_msgs/Image rgb8   (in)
    /segmentation/raw   sensor_msgs/Image mono8  (out) ViPlanner class IDs, see m2f_worker.py
Start:  python3 m2f_ros_bridge.py [--port 8766] [--out /segmentation/raw] [--name m2f_ros_bridge]
(2026-11-10: a second worker + bridge, e.g. Swin-S on --port 8767 --out /segmentation/raw_s, for the
side-by-side rviz view of seg_overlay_view.py; only /segmentation/raw feeds the filter / ViPlanner.)
--conf-out TOPIC (2026-11-17): also publish the worker's per-pixel confidence (mono8, 255 x the probability of
the pixel's class, same header) for semantic_voxel_fusion.py --conf-in.
--rgbd (2026-11-25, m2f_worker.py --rgbd-geo / --rgbd-icp): each /camera/rgb frame goes out with the same-stamp
/camera/depth_sync (32FC1), /camera/pose (only its orientation: the camera attitude, an IMU on the real robot) and
/camera/feet_height (point.z, camera height above the feet from leg FK; all from viplanner_control.py, M2F=ros).
A frame whose companions have not all arrived within 0.5 s goes out with what there is (no depth: plain request).
"""
import argparse
import array
import socket
import struct
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseStamped
from sensor_msgs.msg import Image


def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("worker closed")
        got += k
    return bytes(buf)


class M2FBridge(Node):
    def __init__(self, port, out="/segmentation/raw", name="m2f_ros_bridge", conf_out=None, rgbd=False):
        super().__init__(name)
        self.rgbd = rgbd
        self.pending = {}   # --rgbd: stamp -> {"rgb", "depth", "pose", "feet", "t"}
        self.port = port
        self.conf_pub = self.create_publisher(Image, conf_out, 1) if conf_out else None
        self.conn = None
        self.n = 0
        self.t = 0.0
        self.pub = self.create_publisher(Image, out, 1)
        if rgbd:
            self.create_subscription(Image, "/camera/rgb", lambda m: self.on_part("rgb", m), 4)
            self.create_subscription(Image, "/camera/depth_sync", lambda m: self.on_part("depth", m), 4)
            self.create_subscription(PoseStamped, "/camera/pose", lambda m: self.on_part("pose", m), 4)
            self.create_subscription(PointStamped, "/camera/feet_height", lambda m: self.on_part("feet", m), 4)
            self.create_timer(0.1, self.flush_stale)
        else:
            self.create_subscription(Image, "/camera/rgb", self.on_rgb, 1)
        self.get_logger().info(f"/camera/rgb{' + depth_sync + pose + feet_height' if rgbd else ''} -> m2f_worker "
                               f"127.0.0.1:{port} -> {out}")

    def on_part(self, kind, msg):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        e = self.pending.setdefault(key, {"t": time.time()})
        e[kind] = msg
        if all(k in e for k in ("rgb", "depth", "pose", "feet")):
            self.send_rgbd(self.pending.pop(key))

    def flush_stale(self):
        now = time.time()
        for key in [k for k, e in self.pending.items() if now - e["t"] > 0.5]:
            e = self.pending.pop(key)
            if "rgb" in e:
                self.send_rgbd(e)

    def send_rgbd(self, e):
        if "depth" not in e:
            self.get_logger().warn("no /camera/depth_sync for this frame: plain request", throttle_duration_sec=5.0)
            self.on_rgb(e["rgb"])
            return
        d = e["depth"]
        depth = np.frombuffer(d.data, dtype=np.float32).reshape(d.height, d.step // 4)[:, :d.width]
        q = e["pose"].pose.orientation if "pose" in e else None
        extra = np.array([q.x, q.y, q.z, q.w] if q is not None else [np.nan] * 4, dtype=np.float32)
        extra = np.append(extra, np.float32(e["feet"].point.z if ("feet" in e and q is not None) else np.nan))
        self.on_rgb(e["rgb"], struct.pack("<II", d.height, d.width) + np.ascontiguousarray(depth).tobytes() + extra.tobytes())

    def connect(self):
        while self.conn is None:
            try:
                self.conn = socket.create_connection(("127.0.0.1", self.port), timeout=30.0)
                self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as e:
                self.get_logger().warn(f"m2f_worker not reachable ({e}), retrying")
                time.sleep(1.0)

    def on_rgb(self, msg, rgbd_tail=None):
        """rgbd_tail: --rgbd depth + attitude + height bytes for the worker's RGB-D request (bit 30 of h)."""
        if msg.encoding not in ("rgb8", "bgr8"):
            self.get_logger().warn(f"unsupported encoding {msg.encoding}", throttle_duration_sec=5.0)
            return
        h, w = msg.height, msg.width
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
        if msg.encoding == "bgr8":
            rgb = rgb[..., ::-1]
        t0 = time.time()
        try:
            self.connect()
            flag = 0x40000000 if rgbd_tail is not None else (0x80000000 if self.conf_pub else 0)
            self.conn.sendall(struct.pack("<II", h | flag, w) + np.ascontiguousarray(rgb).tobytes() + (rgbd_tail or b""))
            ids = recv_exact(self.conn, h * w)
            conf = recv_exact(self.conn, h * w) if (self.conf_pub and rgbd_tail is None) else None
        except (OSError, ConnectionError) as e:
            self.get_logger().warn(f"m2f_worker request failed: {e}")
            if self.conn is not None:
                self.conn.close()
            self.conn = None
            return
        out = Image()
        out.header = msg.header
        out.height, out.width = h, w
        out.encoding = "mono8"
        out.is_bigendian = 0
        out.step = w
        out.data = array.array("B", ids)
        self.pub.publish(out)
        if conf is not None:
            cmsg = Image()
            cmsg.header, cmsg.height, cmsg.width = msg.header, h, w
            cmsg.encoding, cmsg.is_bigendian, cmsg.step = "mono8", 0, w
            cmsg.data = array.array("B", conf)
            self.conf_pub.publish(cmsg)
        self.n += 1
        self.t += time.time() - t0
        if self.n % 200 == 0:
            self.get_logger().info(f"{self.n} frames, mean {1000 * self.t / self.n:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--out", default="/segmentation/raw")
    ap.add_argument("--name", default="m2f_ros_bridge")
    ap.add_argument("--conf-out", default=None, help="also publish the per-pixel confidence (mono8) here")
    ap.add_argument("--rgbd", action="store_true", help="send depth + attitude + feet height with each frame")
    args = ap.parse_args()
    rclpy.init()
    node = M2FBridge(args.port, args.out, args.name, args.conf_out, args.rgbd)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
