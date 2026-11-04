#!/usr/bin/env python3
"""elevation_mapping_cupy GridMap -> /elevation/height (sensor_msgs/Image 32FC1).

The Isaac side has humble rclpy without grid_map_msgs, so the elevation layer goes over as an image:
  - pixel (r, c) = cell (r, c) of the GridMap, grid_map's own convention: row r runs from +x to -x and
    column c from +y to -y, i.e. cell (r, c) is at
        x = cx + ((rows - 1) / 2 - r) * res,   y = cy + ((cols - 1) / 2 - c) * res   (odom frame)
  - NaN = never observed
  - header.stamp = the map's stamp; header.frame_id = "odom;<cx>;<cy>;<res>" (Image has no field for
    the map origin)
"""
import numpy as np
import rclpy
from elevation_mapping_cupy.gridmap_utils import decode_multiarray_to_rows_cols
from grid_map_msgs.msg import GridMap
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

LAYER = "elevation"


class ElevationRelay(Node):
    def __init__(self):
        super().__init__("elevation_relay", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(Image, "/elevation/height", 1)
        self.create_subscription(GridMap, "/elevation_mapping_node/elevation_map_raw", self.on_map, 1)
        self.n = 0

    def on_map(self, m):
        if LAYER not in m.layers:
            return
        h = decode_multiarray_to_rows_cols(LAYER, m.data[m.layers.index(LAYER)]).astype(np.float32)
        img = Image()
        img.header.stamp = m.header.stamp
        img.header.frame_id = (f"{m.header.frame_id};{m.info.pose.position.x:.4f};"
                               f"{m.info.pose.position.y:.4f};{m.info.resolution:.4f}")
        img.height, img.width = h.shape
        img.encoding, img.is_bigendian, img.step = "32FC1", 0, h.shape[1] * 4
        img.data = np.ascontiguousarray(h).tobytes()
        self.pub.publish(img)
        self.n += 1
        if self.n == 1:
            self.get_logger().info(f"first map relayed: {h.shape}, {np.isfinite(h).mean():.0%} observed")


def main():
    rclpy.init()
    rclpy.spin(ElevationRelay())


if __name__ == "__main__":
    main()
