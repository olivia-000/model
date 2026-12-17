"""Offline: MULTICAM collection -> ViPlanner training set with 4-camera 3D-fused depth + semantics
(user request 2026-11-17; fusion in multicam_fusion.py, the same code the online node runs).

Input  <src>/multicam/ from `MULTICAM=1 COLLECT=1 ./run_stair_usd.sh` (see viplanner_control.py
       _save_multicam_sample): per camera rgb/, depth/ (uint16 mm), sem_gt/, poses.txt; episodes.txt; cameras.json.
       Plus <src>/intrinsics.txt (cam_front, as every collection).
Output <dst>/depth/N.npy (float32 m, inf = nothing), semantics/N.png (ViPlanner colours), camera_extrinsic.txt,
       intrinsics.txt, maps -> --maps (symlink, the scene's cost map), fusion_report.txt.

Per sample: the four RGB images -> Mask2Former worker as ONE batch request (one forward pass; start the worker
with `conda run -n mask2former_env python m2f_worker.py --model facebook/mask2former-swin-small-coco-panoptic --port 8769`)
-> backproject with each camera's own depth + pose -> one voxel map per episode (reset at every episode start)
-> render into cam_front (the output keeps cam_front's FOV). In parallel (user request 2026-11-17): while the
GPU segments, the geometry (voxel positions, cam_front depth + the voxel behind each pixel) is already fused
and rendered -- classes are only voted and looked up once the segmentation is back -- and the next sample's
files are read ahead. Depth: the whole image from the map (user choice 2026-11-17); pixels the map does not
cover keep inf. Semantics (user choice 2026-11-17, after the smoke test where the fused classes scored below
cam_front alone): cam_front's own Mask2Former label wherever cam_front measured depth this frame, the map's
class only where it did not (closer than 0.52 m, beyond 6 m, no return), cam_front's label again where the map
has no votes either. Camera vote weights (--weights): front-bottom 0 by default -- its Mask2Former called the
close-up treads "wall" 82-86 % of the time (25 % accuracy), so it gives geometry only.
The report compares cam_front alone vs fused against the ground truth: depth error, and pixel accuracy in
three groups (walkable / stairs / obstacle).
Usage (any python3 with numpy + PIL):
  python3 build_multicam_dataset.py --src ../stair_usd_mc_raw --dst ../stair_usd_mc --maps ../stair_usd_scene/maps
"""
import argparse
import importlib.util
import json
import os
import shutil
import socket
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from multicam_fusion import NO_CLASS, SemanticVoxelMap, backproject  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "viplanner_sem_meta", os.path.join(_HERE, "..", "..", "viplanner_core", "viplanner", "config", "viplanner_sem_meta.py"))
vip_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vip_meta)
META = vip_meta.VIPLANNER_SEM_META
ID_COLOR = np.zeros((256, 3), dtype=np.uint8)
for _i, _d in enumerate(META):
    ID_COLOR[_i] = _d["color"]
WALKABLE = {"sidewalk", "crosswalk", "floor", "gravel", "sand", "snow", "indoor_soft", "terrain", "road"}
IGNORE = {"sky", "background"}
# class ID -> group 0 walkable / 1 stairs / 2 obstacle / 3 ignore
ID_GROUP = np.full(256, 3, dtype=np.uint8)
for _i, _d in enumerate(META):
    ID_GROUP[_i] = 3 if _d["name"] in IGNORE else 0 if _d["name"] in WALKABLE else 1 if _d["name"] == "stairs" else 2
COLOR_KEY_GROUP = {(int(d["color"][0]) << 16) | (int(d["color"][1]) << 8) | int(d["color"][2]): ID_GROUP[i]
                   for i, d in enumerate(META)}
CAMS = ("front", "front_bottom", "left_bottom", "right_bottom")


def recv_exact(conn, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("worker closed the connection")
        got += k
    return buf


def segment_batch(conn, rgbs):
    """All images in one request (m2f_worker.py batch mode: header h = 0, then n, then n x (h, w, RGB))."""
    conn.sendall(struct.pack("<III", 0, 0, len(rgbs)) +
                 b"".join(struct.pack("<II", *r.shape[:2]) + np.ascontiguousarray(r).tobytes() for r in rgbs))
    return [np.frombuffer(recv_exact(conn, r.shape[0] * r.shape[1]), dtype=np.uint8).reshape(r.shape[:2]) for r in rgbs]


def segment(conn, rgb):
    h, w = rgb.shape[:2]
    conn.sendall(struct.pack("<II", h, w) + np.ascontiguousarray(rgb).tobytes())
    return np.frombuffer(recv_exact(conn, h * w), dtype=np.uint8).reshape(h, w)


def gt_groups(sem_gt_rgb):
    key = (sem_gt_rgb[..., 0].astype(np.int32) << 16) | (sem_gt_rgb[..., 1].astype(np.int32) << 8) | sem_gt_rgb[..., 2]
    u, inv = np.unique(key, return_inverse=True)
    return np.array([COLOR_KEY_GROUP.get(int(k), 3) for k in u], dtype=np.uint8)[inv].reshape(key.shape)


def load_depth(path):
    mm = np.asarray(Image.open(path), dtype=np.float32)
    return np.where(mm > 0, mm / 1000.0, np.inf).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="MULTICAM collection dir (has multicam/)")
    ap.add_argument("--dst", required=True, help="training env dir to write")
    ap.add_argument("--maps", required=True, help="the scene's cost map dir (symlinked as <dst>/maps)")
    ap.add_argument("--port", type=int, default=8769, help="Mask2Former worker (Swin-S, no smoothing)")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--cap", type=float, default=60.0)
    ap.add_argument("--min-weight", type=float, default=2.0)
    ap.add_argument("--lag", type=int, default=None, help="use this image lag (control steps) from poses_lags.txt")
    ap.add_argument("--weights", default="front=1,front_bottom=0,left_bottom=1,right_bottom=1",
                    help="class-vote weight per camera; 0 = geometry only")
    ap.add_argument("--keep", type=float, default=8.0, help="drop voxels farther than this from the robot (m)")
    ap.add_argument("--single", action="store_true", help="one request per image (worker without batch mode)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples (test)")
    args = ap.parse_args()

    weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(","))}
    mc = os.path.join(args.src, "multicam")
    cams = json.load(open(os.path.join(mc, "cameras.json")))
    if args.lag is None:
        poses = {c: np.loadtxt(os.path.join(mc, c, "poses.txt"), delimiter=",", ndmin=2) for c in CAMS}
    else:   # another image lag than the collection's own (poses_lags.txt holds lags 0..k side by side)
        poses = {c: np.loadtxt(os.path.join(mc, c, "poses_lags.txt"), delimiter=",", ndmin=2)[:, 7 * args.lag:7 * args.lag + 7]
                 for c in CAMS}
    eps = np.loadtxt(os.path.join(mc, "episodes.txt"), delimiter=",", ndmin=2).astype(int)
    n = min(len(eps), *(len(p) for p in poses.values()))
    if args.limit:
        n = min(n, args.limit)
    os.makedirs(os.path.join(args.dst, "depth"), exist_ok=True)
    os.makedirs(os.path.join(args.dst, "semantics"), exist_ok=True)
    shutil.copy(os.path.join(args.src, "intrinsics.txt"), os.path.join(args.dst, "intrinsics.txt"))
    # extrinsics = cam_front's image-time pose (multicam/front/poses.txt, lag-corrected), the pose the fused
    # images are rendered from -- not <src>/camera_extrinsic.txt, which is the pose at the save step
    np.savetxt(os.path.join(args.dst, "camera_extrinsic.txt"), poses["front"][:n], delimiter=",", fmt="%.7f")
    if not os.path.lexists(os.path.join(args.dst, "maps")):
        os.symlink(os.path.abspath(args.maps), os.path.join(args.dst, "maps"))

    conn = socket.create_connection(("127.0.0.1", args.port), timeout=60.0)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    vmap = SemanticVoxelMap(args.voxel, len(META), args.cap)
    fr = cams["front"]
    W, H = fr["res"]
    conf = {k: np.zeros((4, 4), dtype=np.int64) for k in ("front", "fused")}   # gt group x predicted group
    derr = {"fused_vs_front": [0.0, 0]}
    cover = [0, 0]   # pixels with fused depth / with any depth in cam_front
    pool = ThreadPoolExecutor(2)   # file read-ahead + the segmentation request, beside the geometry below

    def load(i):
        idx = eps[i][0]
        imgs = {c: (np.asarray(Image.open(os.path.join(mc, c, "rgb", f"{idx}.png")).convert("RGB")),
                    load_depth(os.path.join(mc, c, "depth", f"{idx}.png"))) for c in CAMS}
        return imgs, np.asarray(Image.open(os.path.join(mc, "front", "sem_gt", f"{idx}.png")).convert("RGB"))

    def seg_all(rgbs):
        return [segment(conn, r) for r in rgbs] if args.single else segment_batch(conn, rgbs)

    ep_prev, t0 = None, time.time()
    nxt = pool.submit(load, 0)
    for i in range(n):
        idx, ep = eps[i]
        if ep != ep_prev:
            vmap.reset()
            ep_prev = ep
        elif i % 20 == 0:   # local map, as the online node (multicam_fusion_node.py)
            vmap.crop(poses["front"][i, :3], args.keep)
        imgs, gt_rgb = nxt.result()
        if i + 1 < n:
            nxt = pool.submit(load, i + 1)
        seg = pool.submit(seg_all, [imgs[c][0] for c in CAMS])
        # geometry while the GPU segments
        handles = {}
        for c in CAMS:
            pts, mask = backproject(imgs[c][1], None, poses[c][i, :3], poses[c][i, 3:7], cams[c]["hfov"])
            handles[c] = (vmap.integrate_geometry(pts), mask)
        f_pos, f_q = poses["front"][i, :3], poses["front"][i, 3:7]
        depth, rows = vmap.render_rows(f_pos, f_q, W, H, fr["hfov"], max_range=fr["range"][1], min_weight=args.min_weight)
        # classes once the segmentation is back
        seg_ids = dict(zip(CAMS, seg.result()))
        for c in CAMS:
            h, mask = handles[c]
            if h is not None and weights[c] > 0:   # weight 0: geometry only, no class votes
                vmap.add_votes(h, seg_ids[c][::2, ::2][mask], weights[c])
        front_ids, front_depth = seg_ids["front"], imgs["front"][1]
        fused_ids = np.where(rows < 0, front_ids, vmap.classes(rows))
        fused_ids = np.where(fused_ids == NO_CLASS, front_ids, fused_ids).astype(np.uint8)
        # "cam_front measured depth here" on the 2x-subsampled grid the online node receives (/multicam/depth)
        front_valid = np.repeat(np.repeat(np.isfinite(front_depth[::2, ::2]), 2, axis=0), 2, axis=1)[:H, :W]
        ids = np.where(front_valid, front_ids, fused_ids).astype(np.uint8)
        np.save(os.path.join(args.dst, "depth", f"{idx}.npy"), depth)
        Image.fromarray(ID_COLOR[ids]).save(os.path.join(args.dst, "semantics", f"{idx}.png"))

        # report: against the ground truth (sem_gt, and the rendered depth before the sensor-range cut is not
        # saved, so "front" depth = what cam_front measured itself)
        g = gt_groups(gt_rgb)
        for k, pred in (("front", front_ids), ("fused", ids)):
            conf[k] += np.bincount(g.ravel().astype(np.int64) * 4 + ID_GROUP[pred].ravel(), minlength=16).reshape(4, 4)
        both = np.isfinite(depth) & np.isfinite(front_depth)
        if both.any():
            derr["fused_vs_front"][0] += float(np.abs(depth[both] - front_depth[both]).sum())
            derr["fused_vs_front"][1] += int(both.sum())
        cover[0] += int(np.isfinite(depth).sum())
        cover[1] += int(np.isfinite(front_depth).sum())
        if (i + 1) % 200 == 0 or i + 1 == n:
            print(f"[build_multicam] {i + 1}/{n} samples, {vmap.n} voxels in episode {ep}, "
                  f"{(time.time() - t0) / (i + 1) * 1000:.0f} ms/sample", flush=True)

    lines = [f"src {args.src}, {n} samples, voxel {args.voxel} m, cap {args.cap}, min weight {args.min_weight}, "
             f"vote weights {args.weights}"]
    names = ("walkable", "stairs", "obstacle")
    for k in ("front", "fused"):
        c = conf[k][:3, :3]
        acc = np.trace(c) / max(c.sum(), 1)
        iou = [c[j, j] / max(c[j].sum() + c[:, j].sum() - c[j, j], 1) for j in range(3)]
        lines.append(f"{k:6s} semantics: pixel acc {100 * acc:5.1f}%  mIoU {100 * np.mean(iou):5.1f}%  " +
                     "  ".join(f"IoU {nm} {100 * v:5.1f}%" for nm, v in zip(names, iou)))
    s, m = derr["fused_vs_front"]
    lines.append(f"fused depth vs cam_front's own: mean |diff| {100 * s / max(m, 1):.1f} cm over {m} px; "
                 f"fused covers {cover[0]} px vs measured {cover[1]} px ({100 * cover[0] / max(cover[1], 1):.0f}%)")
    open(os.path.join(args.dst, "fusion_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
