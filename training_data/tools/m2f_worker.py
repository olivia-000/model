"""Mask2Former inference worker for the ROS2 segmentation pipeline (M2F=ros in run_stair_usd.sh).

Runs on the host in the `mask2former_env` conda env (torch for the RTX 5090 needs Python >= 3.9, so it
cannot load the host's ROS2 foxy rclpy); m2f_ros_bridge.py talks ROS2 and hands it frames over a plain
local TCP socket. Returns a class-ID map, not colours: each pixel is the index of its class in
viplanner_sem_meta.VIPLANNER_SEM_META (unlabelled / unmapped COCO classes -> "static").
    request:  <II h, w> + h*w*3 uint8 RGB     reply: h*w uint8 class IDs
ADE20K models (name contains "ade", e.g. facebook/mask2former-swin-large-ade-semantic) run as semantic
segmentation with ade_vip_map.py's class table; COCO-panoptic ones as before.
--temporal (2026-11-05): semantic scores + motion-compensated fusion with the previous frames
(m2f_temporal.py) against the class flicker while the dog walks; same request / reply.
--query-smooth (2026-11-10): per-query class smoothing instead (m2f_temporal.QuerySmoothing, no optical
flow); --alpha is its current-frame weight. Both flags (2026-11-10): query smoothing first, then the
pixel-level fusion on its scores (--alpha is used by both).
Batch (2026-11-17, the 4-camera fusion): header h = 0 -> <I n> then n x (<II h, w> + RGB); one forward pass
over all n images; reply = the n ID maps back to back. Plain mode only (the --temporal / --query-smooth
history is per image stream). --fp16: autocast the forward pass (faster; numbers change slightly).
Confidence (2026-11-17, for semantic_voxel_fusion --conf-in): header h with bit 31 set (h | 0x80000000) ->
plain-mode reply h*w class IDs (the same as an ordinary request) + h*w uint8 confidence = 255 x the semantic
probability of that pixel's class (same forward pass).
RGB-D (2026-11-25, rgbd_smoothing.py; m2f_ros_bridge.py --rgbd): header h with bit 30 set (h | 0x40000000) ->
RGB as usual, then <II dh, dw> + dh*dw float32 depth (m, distance to the image plane; resized here to h x w) and
5 float32: camera attitude qx qy qz qw (IMU) + camera height above the feet (leg FK; NaN = unknown). Reply h*w IDs.
--rgbd-geo uph|uphr|up|both|bothh|soft: correct the semantic scores with the depth geometry (needs the height);
--rgbd-icp: then the depth-ICP-aligned temporal fusion (FIR, --alpha). Scores: --query-smooth if set, else semantic.
Start:  python m2f_worker.py [--model ...] [--port 8766] [--temporal [--alpha 0.5] [--history fir] [--fb 4]]
                             [--query-smooth [--alpha 0.5] [--sim 0.8]] [--rgbd-geo uph] [--rgbd-icp]
"""
import argparse
import socket
import struct
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from ade_vip_map import build_ade_table
from m2f_temporal import MotionCompensatedFusion, QuerySmoothing, class_matrix, compose_scores, query_outputs, vip_scores
from m2f_test import WALKABLE, build_class_table, segment, vip_meta
from rgbd_smoothing import DepthICP, DepthReprojectionFusion, GeometryPrior

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="facebook/mask2former-swin-large-coco-panoptic")
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--temporal", action="store_true")
ap.add_argument("--alpha", type=float, default=0.5, help="--temporal: weight of the current frame")
ap.add_argument("--history", choices=["iir", "fir"], default="iir",
                help="--temporal: history = previous fused output (iir) or previous raw scores (fir)")
ap.add_argument("--fb", type=float, default=None,
                help="--temporal: forward-backward flow check with this threshold (px) instead of brightness")
ap.add_argument("--query-smooth", action="store_true")
ap.add_argument("--sim", type=float, default=0.8, help="--query-smooth: query embedding similarity threshold")
ap.add_argument("--fp16", action="store_true", help="autocast the forward pass to float16")
ap.add_argument("--rgbd-geo", default="none", choices=["none", "up", "uph", "uphr", "both", "bothh", "soft"],
                help="RGB-D requests: depth-geometry correction of the scores (rgbd_smoothing.GeometryPrior)")
ap.add_argument("--rgbd-icp", action="store_true", help="RGB-D requests: depth-ICP-aligned temporal fusion")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained(args.model)
model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model).to(device).eval()
ADE = "ade" in args.model.lower()
_build = build_ade_table if ADE else build_class_table
table = _build({int(k): v for k, v in model.config.id2label.items()})
VIP_ID = {d["name"]: i for i, d in enumerate(vip_meta.VIPLANNER_SEM_META)}
# ID lookup: index 0 = unlabelled, index cid+1 = model class cid
lut = np.full(max(table) + 2, VIP_ID["static"], dtype=np.uint8)
for cid, name in table.items():
    lut[cid + 1] = VIP_ID.get(name, VIP_ID["static"])
stats = {"n": 0, "t": 0.0, "alpha": 0.0, "bad": 0.0}
cls_to_vip = class_matrix(lut, len(VIP_ID), device)
fusion = MotionCompensatedFusion(base_alpha=args.alpha, history=args.history,
                                 **({"check": "fb", "fb_thresh": args.fb} if args.fb else {}))
qsmooth = QuerySmoothing(alpha=args.alpha, sim_thresh=args.sim)
# RGB-D: ViPlanner classes -> m2f_compare's groups (stairs / walkable / obstacle); corrections write floor / stairs / wall
_vip_group = np.array([0 if d["name"] == "stairs" else (1 if d["name"] in WALKABLE else 2) for d in vip_meta.VIPLANNER_SEM_META])
geo = None if args.rgbd_geo == "none" else GeometryPrior(
    None, None, None, None, variant=args.rgbd_geo, class_group=_vip_group,
    group_target=[VIP_ID["stairs"], VIP_ID["floor"], VIP_ID["wall"]])
rfusion = DepthReprojectionFusion(base_alpha=args.alpha)
icp = DepthICP()
rgbd = {"prev_depth": None, "icp_ok": 0, "icp_n": 0, "geo_up": 0.0, "geo_n": 0}


def segment_rgbd(rgb, depth, cam_q, cam_h):
    """Scores (query-smoothed or semantic) -> depth geometry -> depth-ICP temporal fusion -> class IDs."""
    h, w = rgb.shape[:2]
    if args.query_smooth:
        emb, cls, masks = query_outputs(model, proc, Image.fromarray(rgb), device)
        s = compose_scores(qsmooth(emb, cls, time.time()), masks, cls_to_vip, (w, h))
    else:
        s = vip_scores(model, proc, Image.fromarray(rgb), cls_to_vip, device)
    if geo is not None and np.isfinite(cam_h):
        s = geo(s, depth, cam_q, cam_h)
        rgbd["geo_up"] += geo.last.get("up", geo.last.get("changed", 0.0))
        rgbd["geo_n"] += 1
    if args.rgbd_icp:
        T = None
        if rgbd["prev_depth"] is not None:
            T, _ = icp(rgbd["prev_depth"], depth)
            rgbd["icp_n"] += 1
            rgbd["icp_ok"] += T is not None
            if T is None:
                icp.reset()
        s = rfusion(s, depth, T)
        rgbd["prev_depth"] = depth
    return s.argmax(0).byte().cpu().numpy()


def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("client closed")
        got += k
    return bytes(buf)


def segment_batch(rgbs):
    """Plain-mode class IDs for several images in one forward pass."""
    imgs = [Image.fromarray(r) for r in rgbs]
    sizes = [r.shape[:2] for r in rgbs]
    inputs = proc(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.fp16 and device == "cuda"):
        out = model(**inputs)
    if ADE:
        return [lut[m.cpu().numpy() + 1] for m in proc.post_process_semantic_segmentation(out, target_sizes=sizes)]
    res = []
    for r in proc.post_process_panoptic_segmentation(out, target_sizes=sizes):
        seg = r["segmentation"].cpu().numpy()
        cls = np.full(seg.shape, -1, dtype=np.int32)
        for info in r["segments_info"]:
            cls[seg == info["id"]] = info["label_id"]
        res.append(lut[cls + 1])
    return res


def segment_with_conf(rgb):
    """Plain-mode class IDs (as segment_batch) + uint8 confidence: the semantic probability of each pixel's
    ViPlanner class (compose_scores on the same forward pass), x 255."""
    h, w = rgb.shape[:2]
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.fp16 and device == "cuda"):
        out = model(**inputs)
    if ADE:
        ids = lut[proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].cpu().numpy() + 1]
    else:
        r = proc.post_process_panoptic_segmentation(out, target_sizes=[(h, w)])[0]
        seg = r["segmentation"].cpu().numpy()
        cls = np.full(seg.shape, -1, dtype=np.int32)
        for info in r["segments_info"]:
            cls[seg == info["id"]] = info["label_id"]
        ids = lut[cls + 1]
    with torch.no_grad():
        s = compose_scores(out.class_queries_logits[0].float().softmax(-1), out.masks_queries_logits[0].float().sigmoid(),
                           cls_to_vip, (w, h))
        conf = s.gather(0, torch.as_tensor(ids.astype(np.int64), device=s.device)[None])[0]
    return ids.astype(np.uint8), (conf.clamp(0, 1) * 255).round().byte().cpu().numpy()


def serve(conn):
    while True:
        h, w = struct.unpack("<II", recv_exact(conn, 8))
        if h & 0x40000000:   # RGB-D
            h &= 0x3FFFFFFF
            rgb = np.frombuffer(recv_exact(conn, h * w * 3), dtype=np.uint8).reshape(h, w, 3)
            dh, dw = struct.unpack("<II", recv_exact(conn, 8))
            depth = np.frombuffer(recv_exact(conn, dh * dw * 4), dtype=np.float32).reshape(dh, dw)
            extra = np.frombuffer(recv_exact(conn, 20), dtype=np.float32).astype(np.float64)
            t0 = time.time()
            if (dh, dw) != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            conn.sendall(segment_rgbd(rgb, np.ascontiguousarray(depth), extra[:4], float(extra[4])).tobytes())
            stats["n"] += 1
            stats["t"] += time.time() - t0
            if stats["n"] % 100 == 0:
                print(f"[m2f_worker] {stats['n']} images, mean {1000 * stats['t'] / stats['n']:.0f} ms (RGB-D: geometry on "
                      f"{rgbd['geo_n']}, changed {100 * rgbd['geo_up'] / max(rgbd['geo_n'], 1):.2f}% of pixels; ICP accepted "
                      f"{rgbd['icp_ok']}/{rgbd['icp_n']})", flush=True)
            continue
        if h & 0x80000000:   # IDs + confidence
            h &= 0x7FFFFFFF
            rgb = np.frombuffer(recv_exact(conn, h * w * 3), dtype=np.uint8).reshape(h, w, 3)
            t0 = time.time()
            ids, conf = segment_with_conf(rgb)
            conn.sendall(ids.tobytes() + conf.tobytes())
            stats["n"] += 1
            stats["t"] += time.time() - t0
            if stats["n"] % 200 == 0:
                print(f"[m2f_worker] {stats['n']} images, mean {1000 * stats['t'] / stats['n']:.0f} ms (with confidence)", flush=True)
            continue
        if h == 0:   # batch request
            if args.temporal or args.query_smooth:
                raise ConnectionError("batch requests need the plain mode (no --temporal / --query-smooth)")
            n = struct.unpack("<I", recv_exact(conn, 4))[0]
            rgbs = []
            for _ in range(n):
                bh, bw = struct.unpack("<II", recv_exact(conn, 8))
                rgbs.append(np.frombuffer(recv_exact(conn, bh * bw * 3), dtype=np.uint8).reshape(bh, bw, 3))
            t0 = time.time()
            conn.sendall(b"".join(ids.astype(np.uint8).tobytes() for ids in segment_batch(rgbs)))
            stats["n"] += n
            stats["t"] += time.time() - t0
            if stats["n"] % 200 < n:
                print(f"[m2f_worker] {stats['n']} images, mean {1000 * stats['t'] / stats['n']:.0f} ms per image", flush=True)
            continue
        rgb = np.frombuffer(recv_exact(conn, h * w * 3), dtype=np.uint8).reshape(h, w, 3)
        t0 = time.time()
        if args.temporal:
            if args.query_smooth:
                emb, cls, masks = query_outputs(model, proc, Image.fromarray(rgb), device)
                s = compose_scores(qsmooth(emb, cls, t0), masks, cls_to_vip, (w, h))
            else:
                s = vip_scores(model, proc, Image.fromarray(rgb), cls_to_vip, device)
            s = fusion(s, rgb, t0)
            ids = s.argmax(0).byte().cpu().numpy()
            stats["alpha"] += fusion.last["alpha"]
            stats["bad"] += fusion.last["bad"]
        elif args.query_smooth:
            emb, cls, masks = query_outputs(model, proc, Image.fromarray(rgb), device)
            ids = compose_scores(qsmooth(emb, cls, t0), masks, cls_to_vip, (w, h)).argmax(0).byte().cpu().numpy()
            stats["alpha"] += qsmooth.last["matched"]
        elif ADE:  # semantic: every pixel gets a class
            inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            ids = lut[proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].cpu().numpy() + 1]
        elif args.fp16:
            ids = segment_batch([rgb])[0]
        else:
            ids = lut[segment(model, proc, Image.fromarray(rgb), device) + 1]
        conn.sendall(ids.tobytes())
        stats["n"] += 1
        stats["t"] += time.time() - t0
        if stats["n"] % 200 == 0:
            extra = (f", fusion: mean alpha {stats['alpha'] / stats['n']:.2f}, history rejected on "
                     f"{100 * stats['bad'] / stats['n']:.0f}% of pixels") if args.temporal else (
                f", queries smoothed {100 * stats['alpha'] / stats['n']:.0f}%" if args.query_smooth else "")
            print(f"[m2f_worker] {stats['n']} images, mean {1000 * stats['t'] / stats['n']:.0f} ms{extra}", flush=True)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(1)
print(f"[m2f_worker] {args.model} on {device}{' + query smoothing' if args.query_smooth else ''}{' + temporal fusion (' + args.history + ')' if args.temporal else ''}{' (fp16)' if args.fp16 else ''}{f' + RGB-D geo {args.rgbd_geo}' if geo else ''}{' + RGB-D ICP fusion' if args.rgbd_icp else ''}, listening on 127.0.0.1:{args.port}", flush=True)
while True:
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    fusion.reset()
    qsmooth.reset()
    rfusion.reset()
    icp.reset()
    rgbd["prev_depth"] = None
    try:
        serve(conn)
    except ConnectionError:
        pass
    finally:
        conn.close()
