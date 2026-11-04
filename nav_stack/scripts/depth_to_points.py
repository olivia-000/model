#!/usr/bin/env python3
"""/camera/depth (32FC1, metres) + /camera/camera_info -> /camera/points (PointCloud2, camera_optical).

Replaces depth_image_proc: that one subscribes best-effort, and the 640x360 float depth (920 KB) never
arrived over CycloneDDS -- a large best-effort sample is lost whole when one fragment is (2026-11-04).
Here the depth is read reliable and only every STRIDE-th pixel kept, so the cloud is ~170 KB; at 0.05 m
map cells that still leaves a few points per cell out to ~4 m.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

STRIDE = 4
MAX_RANGE = 6.0   # m, growin's depth camera spec (xacro 0.52 - 6.0 m)


class DepthToPoints(Node):
    def __init__(self):
        super().__init__("depth_to_points", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.k = None
        self.pub = self.create_publisher(PointCloud2, "/camera/points", 2)
        reliable = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, reliable)
        self.create_subscription(Image, "/camera/depth", self.on_depth, reliable)
        self.n = 0

    def on_info(self, m):
        self.k = (m.k[0], m.k[4], m.k[2], m.k[5])

    def on_depth(self, m):
        if self.k is None or m.encoding != "32FC1":
            return
        fx, fy, cx, cy = self.k
        d = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)[::STRIDE, ::STRIDE]
        v, u = np.mgrid[0:m.height:STRIDE, 0:m.width:STRIDE]
        ok = np.isfinite(d) & (d > 0.05) & (d < MAX_RANGE)
        z = d[ok]
        pts = np.stack([(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z], 1).astype(np.float32)
        pc = PointCloud2()
        pc.header = m.header
        pc.height, pc.width = 1, len(pts)
        pc.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
        pc.is_bigendian, pc.point_step, pc.row_step, pc.is_dense = False, 12, 12 * len(pts), True
        pc.data = pts.tobytes()
        self.pub.publish(pc)
        self.n += 1
        if self.n == 1:
            self.get_logger().info(f"first cloud: {len(pts)} points")


def main():
    rclpy.init()
    rclpy.spin(DepthToPoints())


if __name__ == "__main__":
    main()
