#!/usr/bin/env python3
"""Leg odometry's x / y / z error against the sim's truth over time, as an image for an rviz Image panel
(user 2026-12-15 "更清楚直觀": which axis drifts, and when; odom_z_chart.py's height profile stays as it is).

    in   /go2/odom_compare    (viplanner_control.py: ns error = [truth, estimate] now, every 3rd step;
                               DELETEALL at each episode start)
    out  /go2/odom_xyz_chart  sensor_msgs/Image rgb8, at most --hz per second
      title   now dx dy dz |xyz| (estimate - truth, world frame); this episode's mean / max |xyz|, max |dz|
      top     dx red, dy green, dz blue against time (s since the episode started, wall clock)
      bottom  |xyz| (3D error) and its running mean over the episode, 0.1 / 0.3 m bands (green / yellow / red)
              (user 2026-12-15: x, y and z together, not |xy| only)

Start (host python3 + ROS2 foxy):  python3 odom_xyz_chart.py [--hz 2] [--window 0]   (window: last N s, 0 = all)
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

C_X, C_Y, C_Z = "#e03030", "#20b040", "#3070f0"


def render(fig, axe, axn, t, d, window):
    if window > 0:
        k = t >= t[-1] - window
        t, dv = t[k], d[k]
    else:
        dv = d
    n3 = np.linalg.norm(dv, axis=1)
    n3_all = np.linalg.norm(d, axis=1)
    mean3 = np.cumsum(n3_all) / np.arange(1, len(n3_all) + 1)   # running mean over the episode
    if window > 0:
        mean3 = mean3[k]
    now = d[-1]
    axe.cla(); axn.cla()
    axe.plot(t, dv[:, 0], c=C_X, lw=1.8, label="dx")
    axe.plot(t, dv[:, 1], c=C_Y, lw=1.8, label="dy")
    axe.plot(t, dv[:, 2], c=C_Z, lw=1.8, label="dz")
    axe.axhline(0, c="0.4", lw=0.8)
    lim = max(0.2, 1.15 * np.abs(dv).max())
    axe.set_ylim(-lim, lim)
    axe.set_ylabel("est - truth (m)")
    axe.legend(loc="upper left", ncol=3)
    axe.grid(alpha=0.3)
    fig.suptitle(f"now  dx {now[0]:+.2f}   dy {now[1]:+.2f}   dz {now[2]:+.2f}   |xyz| {n3_all[-1]:.2f} m\n"
                 f"episode  mean |xyz| {n3_all.mean():.2f}   max |xyz| {n3_all.max():.2f}   max |dz| {np.abs(d[:, 2]).max():.2f} m",
                 fontsize=13)
    top = max(0.4, 1.15 * n3.max())
    for lo, hi, c in ((0.0, 0.1, "#22aa22"), (0.1, 0.3, "#dddd22"), (0.3, top, "#dd2222")):
        axn.axhspan(lo, min(hi, top), color=c, alpha=0.12, lw=0)
    axn.plot(t, n3, c="k", lw=2.0, label="|xyz|")
    axn.plot(t, mean3, c="#8040c0", lw=1.6, ls="--", label="mean |xyz|")
    axn.legend(loc="upper left", ncol=2)
    axn.set_ylim(0, top)
    axn.set_ylabel("|xyz| (m)")
    axn.set_xlabel("time since the episode started (s)")
    axn.grid(alpha=0.3)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hz", type=float, default=2.0, help="max image rate (wall clock)")
    ap.add_argument("--window", type=float, default=0.0, help="show only the last N s (0: the whole episode)")
    args = ap.parse_args()
    fig, (axe, axn) = plt.subplots(2, 1, figsize=(8, 6), dpi=100, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.88))
    rclpy.init()
    node = rclpy.create_node("odom_xyz_chart")
    pub = node.create_publisher(Image, "/go2/odom_xyz_chart", 1)
    state = {"t0": None, "t": [], "d": [], "last": 0.0}

    def on_marker(m):
        if m.action == Marker.DELETEALL:
            state["t0"], state["t"], state["d"] = None, [], []
            return
        if m.ns != "error" or len(m.points) != 2:
            return
        now = time.time()
        if state["t0"] is None:
            state["t0"] = now
        tr, es = m.points
        state["t"].append(now - state["t0"])
        state["d"].append((es.x - tr.x, es.y - tr.y, es.z - tr.z))
        if len(state["t"]) < 2 or now - state["last"] < 1.0 / args.hz:
            return
        state["last"] = now
        img = render(fig, axe, axn, np.array(state["t"]), np.array(state["d"]), args.window)
        msg = Image()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "odom_xyz_chart"
        msg.height, msg.width = img.shape[:2]
        msg.encoding, msg.step = "rgb8", img.shape[1] * 3
        msg.data = img.tobytes()
        pub.publish(msg)

    node.create_subscription(Marker, "/go2/odom_compare", on_marker, 20)
    node.get_logger().info("/go2/odom_compare -> /go2/odom_xyz_chart (image)")
    rclpy.spin(node)


if __name__ == "__main__":
    main()
