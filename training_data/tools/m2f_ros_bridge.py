"""ROS2 side of the Mask2Former pipeline: /camera/rgb -> m2f_worker.py -> /segmentation/raw.

Runs with the host's system python3 + ROS2 foxy (source /opt/ros/foxy/setup.bash); the model itself
stays in the `mask2former_env` worker, reached over a local TCP socket. The output keeps the input's
header (stamp + frame_id) so the subscriber can match a segmentation to the frame it came from.
    /camera/rgb         sensor_msgs/Image rgb8   (in)
    /segmentation/raw   sensor_msgs/Image mono8  (out) ViPlanner class IDs, see m2f_worker.py
Start:  python3 m2f_ros_bridge.py [--port 8766]
"""
import argparse
import array
import socket
import struct
import time

import numpy as np
import rclpy
from rclpy.node import Node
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
    def __init__(self, port):
        super().__init__("m2f_ros_bridge")
        self.port = port
        self.conn = None
        self.n = 0
        self.t = 0.0
        self.pub = self.create_publisher(Image, "/segmentation/raw", 1)
        self.create_subscription(Image, "/camera/rgb", self.on_rgb, 1)
        self.get_logger().info(f"/camera/rgb -> m2f_worker 127.0.0.1:{port} -> /segmentation/raw")

    def connect(self):
        while self.conn is None:
            try:
                self.conn = socket.create_connection(("127.0.0.1", self.port), timeout=30.0)
                self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as e:
                self.get_logger().warn(f"m2f_worker not reachable ({e}), retrying")
                time.sleep(1.0)

    def on_rgb(self, msg):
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
            self.conn.sendall(struct.pack("<II", h, w) + np.ascontiguousarray(rgb).tobytes())
            ids = recv_exact(self.conn, h * w)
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
        self.n += 1
        self.t += time.time() - t0
        if self.n % 200 == 0:
            self.get_logger().info(f"{self.n} frames, mean {1000 * self.t / self.n:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    rclpy.init()
    node = M2FBridge(args.port)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
