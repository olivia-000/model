#!/usr/bin/env python3
"""Height profile of the truth vs the leg-odometry path as an image, for its own rviz Image panel
(2026-12-03; the floor plan view stays separate).

    in   /go2/odom_compare    (viplanner_control.py: ns truth / legodom LINE_STRIPs, same samples)
    out  /go2/odom_z_chart    sensor_msgs/Image rgb8, at most --hz per second
      top     height vs horizontal distance walked (truth): truth cyan, leg odometry magenta
      bottom  dz = estimate - truth
      title   current dz, dxy, max |dz| of this episode

Start (host python3 + ROS2 foxy):  python3 odom_z_chart.py [--hz 1]
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker


def render(fig, axz, axd, t, e):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1))]
    dz = e[:, 2] - t[:, 2]
    dxy = np.linalg.norm(e[-1, :2] - t[-1, :2])
    axz.cla(); axd.cla()
    axz.plot(s, t[:, 2], c="#00c8d8", lw=2.2, label="truth")
    axz.plot(s, e[:, 2], c="#e040e0", lw=1.6, label="leg odometry")
    axz.set_ylabel("height (m)")
    axz.legend(loc="upper left")
    axz.grid(alpha=0.3)
    axz.set_title(f"now dz {dz[-1]:+.2f} m   dxy {dxy:.2f} m   |   max |dz| {np.abs(dz).max():.2f} m")
    axd.plot(s, dz, c="#e03030", lw=1.6)
    axd.axhline(0, c="0.4", lw=0.8)
    lim = max(0.2, 1.15 * np.abs(dz).max())
    axd.set_ylim(-lim, lim)
    axd.set_ylabel("dz = est - truth (m)")
    axd.set_xlabel("horizontal distance walked (m, truth)")
    axd.grid(alpha=0.3)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=1.0, help="max image rate (wall clock)")
    args = ap.parse_args()
    fig, (axz, axd) = plt.subplots(2, 1, figsize=(8, 6), dpi=100, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.97))
    rclpy.init()
    node = rclpy.create_node("odom_z_chart")
    pub = node.create_publisher(Image, "/go2/odom_z_chart", 1)
    state = {"truth": None, "legodom": None, "last": 0.0}

    def on_marker(m):
        if m.action == Marker.DELETEALL:
            state["truth"] = state["legodom"] = None
            return
        if m.ns not in ("truth", "legodom"):
            return
        state[m.ns] = np.array([(p.x, p.y, p.z) for p in m.points])
        t, e = state["truth"], state["legodom"]
        if t is None or e is None or len(t) != len(e) or len(t) < 2 or time.time() - state["last"] < 1.0 / args.hz:
            return
        state["last"] = time.time()
        img = render(fig, axz, axd, t, e)
        msg = Image()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "odom_z_chart"
        msg.height, msg.width = img.shape[:2]
        msg.encoding, msg.step = "rgb8", img.shape[1] * 3
        msg.data = img.tobytes()
        pub.publish(msg)

    node.create_subscription(Marker, "/go2/odom_compare", on_marker, 20)
    node.get_logger().info("/go2/odom_compare -> /go2/odom_z_chart (image)")
    rclpy.spin(node)


if __name__ == "__main__":
    main()
