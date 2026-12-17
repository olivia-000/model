"""Traversability policy filter between Mask2Former and ViPlanner (M2F=ros in run_stair_usd.sh).

Pixels of classes the policy forbids are relabelled as an obstacle class (policy key "deny_as",
default "static" = black; every obstacle class has the top cost, OBSTACLE_LOSS) so ViPlanner plans
around them. "relabel" maps classes to any other class (user 2026-11-04: {"terrain": "floor"} so grass
the policy allows is walked like floor, cost 0, instead of only "allowed at cost 1.0"); deny wins.
    /segmentation/raw       sensor_msgs/Image mono8   (in)  ViPlanner class IDs (m2f_worker.py)
    /traversability/policy  std_msgs/String           (in)  JSON {"deny": [...], "allow": [...], "deny_as": "wall",
                                                                  "relabel": {"terrain": "floor"}}
    /segmentation/filtered  sensor_msgs/Image mono8   (out) same header as the input
The policy keys are described in policy.yaml, which is loaded at start-up; each policy message
replaces the whole current policy.
Runs with the host's system python3 + ROS2 foxy:  python3 semantic_traversability_filter.py [--policy policy.yaml]
--in: another input topic (2026-11-11: /segmentation/gt, the sim's ground truth, so ViPlanner plans on the
ground truth through the same policy while Mask2Former only runs for the views)
"""
import argparse
import array
import importlib.util
import json
import os

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
CLASS_NAMES = [d["name"] for d in vip_meta.VIPLANNER_SEM_META]
VIP_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
GROUND = {d["name"] for d in vip_meta.VIPLANNER_SEM_META if d["ground"]}
STATIC_ID = VIP_ID["static"]


class TraversabilityFilter(Node):
    def __init__(self, policy, in_topic="/segmentation/raw"):
        super().__init__("semantic_traversability_filter")
        self.lut = np.arange(256, dtype=np.uint8)
        self.set_policy(policy)
        self.pub = self.create_publisher(Image, "/segmentation/filtered", 1)
        self.create_subscription(Image, in_topic, self.on_seg, 1)
        self.create_subscription(String, "/traversability/policy", self.on_policy, 10)

    def set_policy(self, policy):
        deny = set(policy.get("deny") or [])
        allow = policy.get("allow")
        unknown = (deny | set(allow or [])) - set(VIP_ID)
        if unknown:
            self.get_logger().warn(f"unknown class names ignored: {sorted(unknown)}")
        if allow is not None:
            deny |= GROUND - set(allow)
        deny &= set(VIP_ID)
        deny_as = policy.get("deny_as") or "static"
        if deny_as not in VIP_ID:
            self.get_logger().warn(f"unknown deny_as class {deny_as!r}, using static")
            deny_as = "static"
        relabel = policy.get("relabel") or {}
        bad = {k: v for k, v in relabel.items() if k not in VIP_ID or v not in VIP_ID}
        if bad:
            self.get_logger().warn(f"unknown relabel classes ignored: {bad}")
        relabel = {k: v for k, v in relabel.items() if k not in bad and k not in deny}
        lut = np.arange(256, dtype=np.uint8)
        for name, to in relabel.items():
            lut[VIP_ID[name]] = VIP_ID[to]
        for name in deny:
            lut[VIP_ID[name]] = VIP_ID[deny_as]
        self.lut = lut
        self.get_logger().info(f"policy: deny {sorted(deny) or 'nothing'} -> {deny_as}"
                               + (f", relabel {relabel}" if relabel else ""))

    def on_policy(self, msg):
        try:
            policy = json.loads(msg.data)
            if not isinstance(policy, dict):
                raise ValueError("policy must be a JSON object")
        except ValueError as e:
            self.get_logger().error(f"bad policy message, kept the current one: {e}")
            return
        self.set_policy(policy)

    def on_seg(self, msg):
        if msg.encoding != "mono8":
            self.get_logger().warn(f"expected mono8 class IDs, got {msg.encoding}", throttle_duration_sec=5.0)
            return
        ids = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        out = Image()
        out.header = msg.header
        out.height, out.width = msg.height, msg.width
        out.encoding = "mono8"
        out.is_bigendian = 0
        out.step = msg.width
        out.data = array.array("B", self.lut[ids].tobytes())
        self.pub.publish(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(_HERE, "policy.yaml"))
    ap.add_argument("--in", dest="in_topic", default="/segmentation/raw", help="segmentation topic to filter")
    args = ap.parse_args()
    with open(args.policy) as f:
        policy = yaml.safe_load(f) or {}
    rclpy.init()
    node = TraversabilityFilter(policy, args.in_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
