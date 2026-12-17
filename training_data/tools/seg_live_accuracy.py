"""Live accuracy of the two Mask2Former streams against the sim's ground truth (user request 2026-11-10:
while both models run side by side, count how accurate each one is).

Pairs every /segmentation/raw and /segmentation/raw_s frame with the /segmentation/gt frame of the same
stamp (all three keep /camera/rgb's header) and accumulates a confusion matrix per stream, in the same
three groups as m2f_compare.py: stairs, walkable ground (m2f_test.WALKABLE), obstacle (everything else).
Since the finer scene labels (2026-11-10: floor, stairs, wall, fence, ceiling, door, furniture, pole,
traffic_sign, static) also per ViPlanner class: IoU of every class the ground truth contains and their mean
(class mIoU) -- e.g. Mask2Former's "building" for a wall counts as right in the groups but wrong here.
Ground-truth "background" pixels (unlabelled: the robot's own body, the sky) are ignored. Both streams
are the raw segmentation, before the traversability policy. Listens only, publishes nothing.
    /segmentation/gt     mono8 ViPlanner IDs (sim, ISAAC_SEM=1: Isaac Sim's semantic camera)
    /segmentation/raw    mono8 ViPlanner IDs (port 8766 worker; feeds ViPlanner)
    /segmentation/raw_s  mono8 ViPlanner IDs (port 8767 worker)
    /segmentation/fused  mono8 ViPlanner IDs (2026-11-11: Swin-S + 3D voxel accumulation, semantic_voxel_fusion.py;
                         was /segmentation/raw_t = Swin-S + pixel smoothing)
Prints a summary every --every paired frames and writes it to --out (overwritten with the running total).
Start (host python3 + ROS2 foxy):
    python3 seg_live_accuracy.py [--names "Swin-L" "Swin-S" "Swin-S + 3D"] [--every 50] [--out file]
"""
import argparse
import importlib.util
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
NAMES = [d["name"] for d in vip_meta.VIPLANNER_SEM_META]
WALKABLE = {"floor", "sidewalk", "road", "gravel", "sand", "snow", "terrain", "crosswalk"}   # = m2f_test.WALKABLE
GROUPS = ("stairs", "walkable", "obstacle")
GROUP = np.full(256, 2, dtype=np.uint8)   # unknown IDs -> obstacle (the sim colours them black "static")
for _i, _n in enumerate(NAMES):
    GROUP[_i] = 0 if _n == "stairs" else (1 if _n in WALKABLE else 2)
IGNORE_IDS = [NAMES.index("background")]
STREAMS = ("/segmentation/raw", "/segmentation/raw_s", "/segmentation/fused")


def ids_of(msg):
    return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]


class LiveAccuracy(Node):
    def __init__(self, names, every, out):
        super().__init__("seg_live_accuracy")
        self.names, self.every, self.out = names, every, out
        self.gts = {}                                   # last few ground-truth frames by stamp
        self.pending = {t: {} for t in STREAMS}         # predictions that arrived before their ground truth
        self.conf = {t: np.zeros((3, 3), dtype=np.int64) for t in STREAMS}       # [gt group, predicted group]
        self.cls = {t: np.zeros((len(NAMES), 256), dtype=np.int64) for t in STREAMS}   # [gt class, predicted ID]
        self.n = {t: 0 for t in STREAMS}
        self.t_start = time.time()
        self.create_subscription(Image, "/segmentation/gt", self.on_gt, 8)
        for t in STREAMS:
            self.create_subscription(Image, t, lambda m, t=t: self.on_pred(m, t), 8)
        self.get_logger().info("/segmentation/gt vs " + ", ".join(f"{t} ({n})" for t, n in zip(STREAMS, names)))

    @staticmethod
    def key(msg):
        return (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def on_gt(self, msg):
        k = self.key(msg)
        self.gts[k] = ids_of(msg).copy()
        while len(self.gts) > 16:
            self.gts.pop(next(iter(self.gts)))
        for t in STREAMS:
            p = self.pending[t].pop(k, None)
            if p is not None:
                self.score(t, p, self.gts[k])

    def on_pred(self, msg, t):
        k = self.key(msg)
        p = ids_of(msg).copy()
        if k in self.gts:
            self.score(t, p, self.gts[k])
        else:
            self.pending[t][k] = p
            while len(self.pending[t]) > 16:
                self.pending[t].pop(next(iter(self.pending[t])))

    def score(self, t, pred, gt):
        if pred.shape != gt.shape:
            return
        m = ~np.isin(gt, IGNORE_IDS)
        g, p = gt[m].astype(np.int64), pred[m].astype(np.int64)
        self.conf[t] += np.bincount(3 * GROUP[g] + GROUP[p], minlength=9).reshape(3, 3)
        self.cls[t] += np.bincount(256 * g + p, minlength=len(NAMES) * 256).reshape(len(NAMES), 256)
        self.n[t] += 1
        if t == STREAMS[0] and self.n[t] % self.every == 0:
            self.report()

    def report(self):
        lines = [f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] live accuracy vs ground truth "
                 f"({time.time() - self.t_start:.0f} s, ground-truth background ignored, groups as m2f_compare.py)"]
        for t, name in zip(STREAMS, self.names):
            c = self.conf[t]
            tp = np.diag(c)
            iou = tp / np.maximum(c.sum(0) + c.sum(1) - tp, 1)
            lines.append(f"  {name:28s} {self.n[t]:5d} frames  pixel acc {100 * tp.sum() / max(c.sum(), 1):5.1f}%  "
                         f"mIoU {100 * iou.mean():5.1f}%  " + "  ".join(f"IoU {g} {100 * v:5.1f}%" for g, v in zip(GROUPS, iou)))
            rows = c / np.maximum(c.sum(1, keepdims=True), 1)
            lines.append("      ground truth -> predicted  " + "  ".join(f"{g:>8s}" for g in GROUPS))
            for g, r in zip(GROUPS, rows):
                lines.append(f"      {g:9s}                  " + "  ".join(f"{100 * v:7.1f}%" for v in r))
            k = self.cls[t]
            present = np.nonzero(k.sum(1))[0]
            ciou = {gi: k[gi, gi] / max(k[gi].sum() + k[:, gi].sum() - k[gi, gi], 1) for gi in present}
            lines.append(f"      per class: class acc {100 * k[present, present].sum() / max(k.sum(), 1):5.1f}%  "
                         f"class mIoU {100 * np.mean(list(ciou.values())) if ciou else 0:5.1f}%  "
                         + "  ".join(f"{NAMES[gi]} {100 * v:.1f}%" for gi, v in ciou.items()))
            for gi in present:   # per ground-truth class: what it was taken for
                r = self.cls[t][gi]
                top = np.argsort(r)[::-1][:4]
                lines.append(f"      {NAMES[gi]:9s} -> " + ", ".join(
                    f"{NAMES[j] if j < len(NAMES) else j} {100 * r[j] / r.sum():.0f}%" for j in top if r[j] > 0))
        text = "\n".join(lines)
        print(text, flush=True)
        if self.out:
            with open(self.out, "w") as f:
                f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs=3, default=["Swin-L", "Swin-S", "Swin-S + 3D"],
                    help="what runs behind /segmentation/raw, /segmentation/raw_s and /segmentation/fused")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(_HERE, "..", f"live_accuracy_{time.strftime('%Y-%m-%d')}.txt"))
    args = ap.parse_args()
    rclpy.init()
    node = LiveAccuracy(args.names, args.every, args.out)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.report()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
