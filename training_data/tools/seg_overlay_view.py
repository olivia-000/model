"""RViz view: the dog's camera image with a semi-transparent Mask2Former segmentation on top (user
request 2026-11-10), to compare Swin-L and Swin-S side by side on the same frames.

The segmentation is the raw one, before the traversability policy, and every region of >= 1 % of the image
gets its ViPlanner class name (as annotate_semantic_view in viplanner_control.py). Each segmentation is
paired with the /camera/rgb frame of the same stamp (the bridges keep the input header). View only:
nothing here goes to ViPlanner.
    /camera/rgb            sensor_msgs/Image rgb8  (in)
    /segmentation/raw      mono8 ViPlanner IDs (in, Swin-L: the one ViPlanner uses)  -> /go2/seg_overlay_l
    /segmentation/raw_s    mono8 ViPlanner IDs (in, Swin-S: view only)               -> /go2/seg_overlay_s
    /segmentation/gt       mono8 ViPlanner IDs (in, the sim's ground truth, 2026-11-10) -> /go2/seg_overlay_gt
    /segmentation/fused    mono8 ViPlanner IDs (in, 2026-11-11: Swin-S + 3D voxel accumulation, semantic_voxel_fusion.py;
                           was /segmentation/raw_t = Swin-S + pixel smoothing, port 8768)       -> /go2/seg_overlay_t
Start (host python3 + ROS2 foxy):  python3 seg_overlay_view.py [--alpha 0.5] [--titles L S GT T] [--font-size 14] [--upscale 4]
--titles: the model names written on the views, when the workers behind the topics change
(2026-11-10: "Swin-S + query smoothing" on the /segmentation/raw slot).
"""
import argparse
import array
import importlib.util
import os

import numpy as np
import rclpy
from PIL import Image as PImage, ImageDraw, ImageFont
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from scipy import ndimage
from sensor_msgs.msg import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
META = vip_meta.VIPLANNER_SEM_META
ID_COLOR = np.zeros((256, 3), dtype=np.uint8)   # unknown IDs -> black, as in viplanner_control.py
for _i, _d in enumerate(META):
    ID_COLOR[_i] = _d["color"]
STREAMS = (("/segmentation/raw", "/go2/seg_overlay_l", "Swin-L"), ("/segmentation/raw_s", "/go2/seg_overlay_s", "Swin-S"),
           ("/segmentation/gt", "/go2/seg_overlay_gt", "Ground truth (Isaac semantic camera)"),
           ("/segmentation/fused", "/go2/seg_overlay_t", "Swin-S + 3D accumulation"))
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def overlay(rgb, ids, alpha, font, title, upscale=1):
    """rgb H x W x 3, ids H x W ViPlanner IDs -> blended image with class names (and the model name).
    upscale: the image enlarged that many times before the text goes on, so the text stays sharp in rviz
    (user 2026-12-15: on Go2's 256 x 144 camera the 7 px labels, stretched by rviz, were blurred)."""
    out = (rgb.astype(np.float32) * (1 - alpha) + ID_COLOR[ids].astype(np.float32) * alpha).astype(np.uint8)
    img = PImage.fromarray(out)
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), PImage.BILINEAR)
    draw = ImageDraw.Draw(img)

    def text(x, y, s, centre=True, font=font):
        w, h = draw.textsize(s, font=font)   # Pillow 7 (foxy's python3): no anchor="mm" yet
        if centre:
            x, y = x - w // 2, y - h // 2
        draw.text((x, y), s, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))

    h, w = ids.shape
    small = ids[::2, ::2]   # regions on a half-resolution grid: same result, 4x less labelling work
    for k in np.unique(small):
        comp, n = ndimage.label(small == k)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        for i in np.nonzero(sizes >= 0.01 * small.size)[0]:   # regions >= 1 % of the image
            ys, xs = np.nonzero(comp == i + 1)
            j = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)   # region pixel nearest its centroid
            text(2 * upscale * int(xs[j]), 2 * upscale * int(ys[j]), META[k]["name"] if k < len(META) else "?")
    tf = font   # the title shrunk to the image width (a large --font-size cut it off, 2026-12-15)
    while draw.textsize(title, font=tf)[0] > img.width - 12 and getattr(tf, "size", 0) > 10:
        tf = ImageFont.truetype(FONT_PATH, tf.size - 2)
    text(6, 4, title, centre=False, font=tf)
    return np.asarray(img)


class SegOverlayView(Node):
    def __init__(self, alpha, titles=None, font_size=14, upscale=1):
        super().__init__("seg_overlay_view")
        self.alpha = alpha
        self.upscale = max(1, int(upscale))
        try:
            self.font = ImageFont.truetype(FONT_PATH, font_size)
        except OSError:
            self.font = ImageFont.load_default()
        self.rgbs = {}   # last few camera frames by stamp
        self.create_subscription(Image, "/camera/rgb", self.on_rgb, 4)
        for (seg_topic, out_topic, title), t in zip(STREAMS, list(titles or []) + [None] * len(STREAMS)):
            title = t or title
            pub = self.create_publisher(Image, out_topic, 1)
            self.create_subscription(Image, seg_topic, lambda m, p=pub, t=title: self.on_seg(m, p, t), 4)
            self.get_logger().info(f"/camera/rgb + {seg_topic} -> {out_topic}")

    def on_rgb(self, msg):
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        rgb = rgb.reshape(msg.height, msg.width, 3)
        self.rgbs[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = rgb[..., ::-1] if msg.encoding == "bgr8" else rgb
        while len(self.rgbs) > 8:
            self.rgbs.pop(next(iter(self.rgbs)))

    def on_seg(self, msg, pub, title):
        rgb = self.rgbs.get((msg.header.stamp.sec, msg.header.stamp.nanosec))
        if rgb is None or rgb.shape[:2] != (msg.height, msg.width):
            return
        ids = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        img = np.ascontiguousarray(overlay(rgb, ids, self.alpha, self.font, title, self.upscale))
        out = Image()
        out.header = msg.header
        out.height, out.width = img.shape[:2]
        out.encoding, out.is_bigendian, out.step = "rgb8", 0, img.shape[1] * 3
        out.data = array.array("B", img.tobytes())
        pub.publish(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5, help="opacity of the segmentation colours")
    ap.add_argument("--titles", nargs="+", default=None,
                    help="names written on the /go2/seg_overlay_l, _s, _gt, _t views (missing ones keep the default)")
    ap.add_argument("--font-size", type=int, default=14,
                    help="label / title font size in px (2026-12-09: 14 is large on Go2's 256 x 144 camera)")
    ap.add_argument("--upscale", type=int, default=1,
                    help="enlarge the image this many times before the text goes on (sharp text; font size in output px)")
    args = ap.parse_args(remove_ros_args()[1:])   # --ros-args (e.g. -r remaps) go to rclpy
    rclpy.init()
    node = SegOverlayView(args.alpha, args.titles, args.font_size, args.upscale)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
