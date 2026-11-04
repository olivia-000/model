#!/usr/bin/env python3
"""OpenVINS -> /vio/odom + TF odom -> base_link.

OpenVINS publishes /ov_msckf/odomimu (frame "global", child "imu"); the sim's IMU is base_link itself,
so this only renames the frames. elevation_mapping_cupy reads the TF, viplanner_control reads /vio/odom.
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import TransformBroadcaster


class VioRelay(Node):
    def __init__(self):
        super().__init__("vio_relay", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(Odometry, "/vio/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/ov_msckf/odomimu", self.on_odom, 10)
        self.n = 0

    def on_odom(self, m):
        m.header.frame_id, m.child_frame_id = "odom", "base_link"
        self.pub.publish(m)
        t = TransformStamped()
        t.header = m.header
        t.child_frame_id = "base_link"
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = q
        self.tf.sendTransform(t)
        self.n += 1
        if self.n == 1:
            self.get_logger().info("first VIO estimate relayed")


def main():
    rclpy.init()
    rclpy.spin(VioRelay())


if __name__ == "__main__":
    main()
