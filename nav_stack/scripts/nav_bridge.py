#!/usr/bin/env python3
"""All of the nav stack's own nodes in one process (one DDS participant).

With each in its own process the host ran out of CycloneDDS participant indices ("Failed to find a free
participant index for domain 60", 2026-11-04) and a restarted OpenVINS could not come back. Runs:
  ov_supervisor     waits for the camera TF + camera_info, writes the OpenVINS config, runs / restarts it
  vio_relay         /ov_msckf/odomimu -> /vio/odom + TF odom -> base_link
  depth_to_points   /camera/depth -> /camera/points
  elevation_relay   elevation map -> /elevation/height
"""
import rclpy
from rclpy.executors import SingleThreadedExecutor

from depth_to_points import DepthToPoints
from elevation_relay import ElevationRelay
from start_vio import OvSupervisor, wait_inputs, write_config
from vio_relay import VioRelay


def main():
    rclpy.init()
    nodes = [VioRelay(), DepthToPoints(), ElevationRelay()]
    tf, info = wait_inputs(nodes[0])
    nodes.append(OvSupervisor(write_config(tf, info)))
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    try:
        ex.spin()
    finally:
        sup = nodes[-1]
        if sup.proc is not None and sup.proc.poll() is None:
            sup.proc.terminate()


if __name__ == "__main__":
    main()
