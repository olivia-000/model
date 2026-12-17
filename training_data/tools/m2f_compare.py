"""Compare Mask2Former models (e.g. Swin-S vs Swin-L, COCO panoptic) on sim images with ground truth.

User request 2026-11-04: accuracy and per-image inference time on the RTX 5090. Uses m2f_test.py's
class table and segmentation (the same as m2f_worker.py feeds ViPlanner). The sim's ground truth only
has floor / stairs / wall / railing (grass is labelled floor there), so pixels are scored in three
groups -- stairs, walkable ground (floor, terrain, sidewalk, ...), obstacle (everything else, and
pixels Mask2Former leaves unlabelled, which the worker turns into "static").

Run in the mask2former_env conda env, with nothing else using the GPU for fair timing:
    python m2f_compare.py <data_dir> [<data_dir> ...] [--models a b] [--every 1] [--warmup 5]
                          [--modes panoptic semantic temporal]
Prints per dataset and model: pixel accuracy, IoU per group, mIoU; ms/image (mean, median, p95,
including pre/post-processing, CUDA-synchronised) and peak GPU memory.
Modes (2026-11-05): panoptic = what m2f_worker.py returns by default; semantic = m2f_temporal.vip_scores
argmax; temporal = vip_scores + MotionCompensatedFusion (m2f_worker.py --temporal). Frames are fed in
file order, i.e. as the sim recorded them. "flicker" = share of pixels whose predicted group changes from
the previous frame although the ground truth there stays the same; "flip-flop" = t-1 == t+1 != t there;
"ghost" = moving pixels where the fused output differs from the frame's own prediction; "fixed" / "broke" =
pixels the fusion made right / wrong compared with the frame's own prediction (2026-11-06).
--variants / --sizes: see m2f_temporal.MotionCompensatedFusion and evaluate().
query (2026-11-10) = m2f_temporal.QuerySmoothing, per-query class smoothing; --qvariants emb | index, plus
'+sim<x>' (similarity threshold, default 0.5), e.g. emb emb+sim0.8 index.
query+temporal (2026-11-10) = query smoothing (--qvariants) then the pixel fusion (--variants) on its scores.
rgbd / query+rgbd (2026-11-25) = semantic / query-smoothed scores, then rgbd_smoothing's depth geometry (C) and
depth-aligned temporal fusion (A1); --rvariants <pose>:<geo>, pose icp | gt | none (gt = the recorded camera
poses, for comparison only), geo up | uph | uphr | both | bothh | soft | none (needs <data_dir>/proprio.npz: leg FK + IMU), e.g.
icp:none gt:none none:up icp:up. With proprio.npz, every mode's history is also reset at episode changes.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from m2f_temporal import MotionCompensatedFusion, QuerySmoothing, class_matrix, compose_scores, query_outputs, vip_scores
from m2f_test import GT, WALKABLE, build_class_table, segment, vip_meta
from rgbd_smoothing import DepthICP, DepthReprojectionFusion, GeometryPrior, pose_matrix

GROUPS = ("stairs", "walkable", "obstacle")
GT_GROUP = {"floor": 1, "stairs": 0, "wall": 2, "railing": 2}
_GROWIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "1013", "growin_description")
LEG_URDF = os.path.join(_GROWIN, "urdf", "growin.urdf")   # rgbd geo: the robot the proprio.npz sets were recorded with
LEG_FOOT_MESHES = [os.path.join(_GROWIN, "meshes", f"{leg}_foot.STL") for leg in ("FL", "FR", "RL", "RR")]


def load_set(data_dir, every):
    files = sorted(glob.glob(os.path.join(data_dir, "rgb", "*.png")),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))[::every]
    out = []
    for f in files:
        gt = np.asarray(Image.open(os.path.join(data_dir, "semantics", os.path.basename(f))).convert("RGB"))
        g = np.full(gt.shape[:2], 255, dtype=np.uint8)   # 255 = not one of the ground-truth colours: ignored
        for name, c in GT.items():
            g[np.all(gt == np.array(c, dtype=np.uint8), axis=-1)] = GT_GROUP[name]
        out.append((Image.open(f).convert("RGB"), g, int(os.path.splitext(os.path.basename(f))[0])))
    return out


def load_aux(data_dir):
    """rgbd modes: camera poses and (if recorded) proprio.npz of a set; depth is read per frame."""
    prop = os.path.join(data_dir, "proprio.npz")
    return {"dir": data_dir, "ext": np.loadtxt(os.path.join(data_dir, "camera_extrinsic.txt"), delimiter=","),
            "prop": dict(np.load(prop)) if os.path.exists(prop) else None}


def variant_options(variant):
    """'iir' | 'fir', plus '+fb', '+motion<px>', '+tex<grad>' -> MotionCompensatedFusion options."""
    parts = variant.split("+")
    opts = {"history": parts[0]}
    for p in parts[1:]:
        if p.startswith("fb"):
            opts["check"] = "fb"
            if p[2:]:
                opts["fb_thresh"] = float(p[2:])
        elif p.startswith("motion"):
            opts["motion_ref"] = float(p[6:] or 8)
        elif p.startswith("tex"):
            opts["tex_thresh"] = float(p[3:] or 4)
        else:
            raise ValueError(f"unknown variant part {p!r}")
    return opts


def evaluate(model_name, sets, warmup, device, mode="panoptic", alpha=0.5, size=None, variant="iir", aux=None):
    # size (W, H): resize the image ourselves (multiples of 32, so the processor adds no padding) and
    # turn the processor's own resize (to its config size, 384 x 384 for the COCO models) off --
    # as CARLAtoreal's gen_instance_maps.py does (do_resize=False at 1024 x 512), 2026-11-06
    proc = (AutoImageProcessor.from_pretrained(model_name) if size is None
            else AutoImageProcessor.from_pretrained(model_name, do_resize=False))
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(device).eval()
    table = build_class_table({int(k): v for k, v in model.config.id2label.items()})
    # model class id + 1 -> group (index 0 = unlabelled -> obstacle, like the worker's "static")
    lut = np.full(max(table) + 2, 2, dtype=np.uint8)
    for cid, name in table.items():
        lut[cid + 1] = 0 if name == "stairs" else (1 if name in WALKABLE else 2)
    # semantic / temporal: scores over the three groups directly (same sums as the worker's ViPlanner IDs)
    cls_to_grp = class_matrix(lut, 3, device)
    qfusion = icp = geo = None
    pose_src = "none"
    if mode in ("rgbd", "query+rgbd"):
        if mode == "query+rgbd":
            variant, qvar = variant.split("|")
            q = qvar.split("+")
            qfusion = QuerySmoothing(alpha=alpha, match=q[0],
                                     **{"sim_thresh": float(p[3:]) for p in q[1:] if p.startswith("sim")})
        pose_src, geo_var = variant.split(":")
        fusion = DepthReprojectionFusion(base_alpha=alpha)
        icp = DepthICP() if pose_src == "icp" else None
        rgbd_state = {"prev_depth": None, "geo_ms": [], "icp_ms": [], "icp_ok": [], "geo_up": [], "geo_down": []}
    elif mode == "query+temporal":
        variant, qvar = variant.split("|")
        q = qvar.split("+")
        qfusion = QuerySmoothing(alpha=alpha, match=q[0],
                                 **{"sim_thresh": float(p[3:]) for p in q[1:] if p.startswith("sim")})
        fusion = MotionCompensatedFusion(base_alpha=alpha, **variant_options(variant))
    elif mode == "query":
        q = variant.split("+")
        fusion = QuerySmoothing(alpha=alpha, match=q[0],
                                **{"sim_thresh": float(p[3:]) for p in q[1:] if p.startswith("sim")})
    else:
        fusion = MotionCompensatedFusion(base_alpha=alpha, **variant_options(variant))
    raw_p = [None]   # temporal: the current frame's own (unfused) prediction, for the ghost metric

    def predict(img, t, fa=None):
        """fa (rgbd modes): this frame's depth, recorded relative pose cur <- prev, proprio row; None = warm-up."""
        x = img if size is None else img.resize(size, Image.BILINEAR)
        if mode == "panoptic":
            p = lut[segment(model, proc, x, device) + 1]
        elif mode in ("rgbd", "query+rgbd"):
            if qfusion is not None:
                emb, cls, masks = query_outputs(model, proc, x, device)
                raw_p[0] = compose_scores(cls, masks, cls_to_grp, x.size).argmax(0).byte().cpu().numpy()
                s = compose_scores(qfusion(emb, cls, t), masks, cls_to_grp, x.size)
            else:
                s = vip_scores(model, proc, x, cls_to_grp, device)
                raw_p[0] = s.argmax(0).byte().cpu().numpy()
            if fa is not None:
                depth = fa["depth"]
                if geo is not None and fa["prop"] is not None:
                    t0 = time.perf_counter()
                    cq, ch = geo.camera_inputs(fa["prop"]["dof_pos"], fa["prop"]["base_quat_wxyz"], fa["prop"]["planted"])
                    s = geo(s, depth, cq, ch)
                    rgbd_state["geo_ms"].append(1000 * (time.perf_counter() - t0))
                    rgbd_state["geo_up"].append(geo.last.get("up", geo.last.get("changed", 0.0)))
                    rgbd_state["geo_down"].append(geo.last.get("down", 0.0))
                if pose_src != "none":
                    T = None
                    if pose_src == "gt":
                        T = fa["T_gt"]
                    elif rgbd_state["prev_depth"] is not None:
                        t0 = time.perf_counter()
                        T, _ = icp(rgbd_state["prev_depth"], depth)
                        rgbd_state["icp_ms"].append(1000 * (time.perf_counter() - t0))
                        rgbd_state["icp_ok"].append(T is not None)
                        if T is None:
                            icp.reset()
                    s = fusion(s, depth, T)
                    rgbd_state["prev_depth"] = depth
            p = s.argmax(0).byte().cpu().numpy()
        elif mode == "query+temporal":
            emb, cls, masks = query_outputs(model, proc, x, device)
            raw_p[0] = compose_scores(cls, masks, cls_to_grp, x.size).argmax(0).byte().cpu().numpy()
            s = fusion(compose_scores(qfusion(emb, cls, t), masks, cls_to_grp, x.size), np.asarray(x), t)
            p = s.argmax(0).byte().cpu().numpy()
        elif mode == "query":
            emb, cls, masks = query_outputs(model, proc, x, device)
            raw_p[0] = compose_scores(cls, masks, cls_to_grp, x.size).argmax(0).byte().cpu().numpy()
            p = compose_scores(fusion(emb, cls, t), masks, cls_to_grp, x.size).argmax(0).byte().cpu().numpy()
        else:
            s = vip_scores(model, proc, x, cls_to_grp, device)
            if mode == "temporal":
                raw_p[0] = s.argmax(0).byte().cpu().numpy()
                s = fusion(s, np.asarray(x), t)
            p = s.argmax(0).byte().cpu().numpy()
        return p if size is None else np.asarray(Image.fromarray(p).resize(img.size, Image.NEAREST))

    first = next(iter(sets.values()))[0][0]
    for _ in range(warmup):
        predict(first, 0.0)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    res = {}
    for set_name, frames in sets.items():
        fusion.reset()
        if qfusion is not None:
            qfusion.reset()
        sa = (aux or {}).get(set_name)
        prop = sa["prop"] if sa is not None else None
        if mode in ("rgbd", "query+rgbd"):
            rgbd_state.update(prev_depth=None, geo_ms=[], icp_ms=[], icp_ok=[], geo_up=[], geo_down=[])
            if icp is not None:
                icp.reset()
            geo = None
            if geo_var != "none":
                if prop is None:
                    print(f"  [{set_name}] no proprio.npz: geometry ({geo_var}) skipped for this set")
                else:
                    geo = GeometryPrior(LEG_URDF, LEG_FOOT_MESHES, prop["cam_local_pos"][0],
                                        prop["cam_local_quat_wxyz"][0], variant=geo_var)
        conf = np.zeros((3, 3), dtype=np.int64)   # [ground truth, prediction]
        times = []
        flick = [0, 0]
        flick_grp = np.zeros((2, 3))   # per predicted group: flips, pixels (GT unchanged)
        alt = [0, 0]                   # single-frame flip-flops (t-1 == t+1 != t, GT unchanged over the three)
        ghost = [0, 0]                 # moving pixels where the output differs from the frame's own prediction
        fixed = [0, 0, 0]              # temporal vs the frame's own prediction, by ground truth: fixed, broke, pixels
        prev = prev2 = None
        prev_n = None
        for i, (img, g, n) in enumerate(frames):
            if prop is not None and n >= len(prop["episode"]):   # still being recorded (written every 25 samples)
                break
            if prop is not None and prev_n is not None and prop["episode"][n] != prop["episode"][prev_n]:
                # new episode: the dog was respawned, no frame-to-frame relation (all modes)
                fusion.reset()
                if qfusion is not None:
                    qfusion.reset()
                if mode in ("rgbd", "query+rgbd"):
                    rgbd_state["prev_depth"] = None
                prev = prev2 = None
            fa = None
            if mode in ("rgbd", "query+rgbd"):
                fa = {"depth": np.load(os.path.join(sa["dir"], "depth", f"{n}.npy")).squeeze().astype(np.float32),
                      "T_gt": (np.linalg.inv(pose_matrix(sa["ext"][n])) @ pose_matrix(sa["ext"][prev_n])
                               if prev_n is not None and rgbd_state["prev_depth"] is not None else None),
                      "prop": {k: v[n] for k, v in prop.items()} if prop is not None else None}
            prev_n = n
            t0 = time.perf_counter()
            p = predict(img, 0.1 * i, fa)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            m = g != 255
            conf += np.bincount(3 * g[m].astype(np.int64) + p[m], minlength=9).reshape(3, 3)
            if prev is not None:
                same = m & (prev[1] == g)
                flip = same & (prev[0] != p)
                flick[0] += int(flip.sum())
                flick[1] += int(same.sum())
                flick_grp[0] += np.bincount(prev[0][flip], minlength=3)
                flick_grp[1] += np.bincount(prev[0][same], minlength=3)
                if prev2 is not None:
                    same3 = same & (prev2[1] == g)
                    alt[0] += int((same3 & (prev2[0] == p) & (prev[0] != p)).sum())
                    alt[1] += int(same3.sum())
            if mode in ("temporal", "query+temporal", "rgbd", "query+rgbd") and fusion.last.get("mag") is not None:
                mv = cv2.resize(fusion.last["mag"], p.shape[::-1]) > 1.0   # > 2 px at full resolution
                ghost[0] += int((mv & (p != raw_p[0])).sum())
                ghost[1] += int(mv.sum())
            if mode in ("temporal", "query", "query+temporal", "rgbd", "query+rgbd"):
                fixed[0] += int((m & (p == g) & (raw_p[0] != g)).sum())
                fixed[1] += int((m & (p != g) & (raw_p[0] == g)).sum())
                fixed[2] += int(m.sum())
            prev2, prev = prev, (p, g)
        extra = {"flicker": flick[0] / max(flick[1], 1), "alt": alt[0] / max(alt[1], 1),
                 "ghost": ghost[0] / max(ghost[1], 1),
                 "fixed": fixed[0] / max(fixed[2], 1), "broke": fixed[1] / max(fixed[2], 1),
                 "flicker_by_group": flick_grp[0] / np.maximum(flick_grp[1], 1),
                 "share_by_group": flick_grp[1] / max(flick_grp[1].sum(), 1)}
        if mode in ("rgbd", "query+rgbd"):
            extra["rgbd"] = {k: np.array(v, dtype=np.float64) for k, v in rgbd_state.items() if k != "prev_depth"}
        res[set_name] = (conf, np.array(times) * 1000.0, frames[0][0].size, extra)
    mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    del model
    torch.cuda.empty_cache()
    return res, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dirs", nargs="+")
    ap.add_argument("--models", nargs="+", default=["facebook/mask2former-swin-small-coco-panoptic",
                                                     "facebook/mask2former-swin-large-coco-panoptic"])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--modes", nargs="+", default=["panoptic"], choices=["panoptic", "semantic", "temporal", "query", "query+temporal", "rgbd", "query+rgbd"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.5], help="temporal: base_alpha values to try")
    ap.add_argument("--sizes", nargs="+", default=["default"],
                    help="model input W x H (e.g. 640x352; multiples of 32), or 'default' (processor resize)")
    ap.add_argument("--variants", nargs="+", default=["iir"],
                    help="temporal fusion variants, e.g. iir fir fir+fb3 fir+fb3+motion8 fir+fb3+motion8+tex4 "
                         "(fb<px>: forward-backward threshold, default 1.5)")
    ap.add_argument("--qvariants", nargs="+", default=["emb"],
                    help="query smoothing: emb | index, plus +sim<x> (embedding similarity threshold)")
    ap.add_argument("--rvariants", nargs="+", default=["icp:up"],
                    help="rgbd: <pose>:<geo>, pose icp | gt | none, geo up | uph | uphr | both | bothh | soft | none")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    sets = {os.path.basename(os.path.normpath(d)): load_set(d, args.every) for d in args.data_dirs}
    aux = {os.path.basename(os.path.normpath(d)): load_aux(d) for d in args.data_dirs}
    for n, fr in sets.items():
        print(f"set {n}: {len(fr)} images {fr[0][0].size[0]}x{fr[0][0].size[1]}")
    runs = [(m, md, a, sz, v) for m in args.models for md in args.modes
            for a in (args.alphas if md in ("temporal", "query", "query+temporal", "rgbd", "query+rgbd") else [None]) for sz in args.sizes
            for v in (args.variants if md == "temporal" else args.qvariants if md == "query"
                      else [f"{tv}|{qv}" for tv in args.variants for qv in args.qvariants] if md == "query+temporal"
                      else args.rvariants if md == "rgbd"
                      else [f"{rv}|{qv}" for rv in args.rvariants for qv in args.qvariants] if md == "query+rgbd" else [None])]
    for model_name, mode, alpha, sz, var in runs:
        size = None if sz == "default" else tuple(int(v) for v in sz.split("x"))
        res, mem = evaluate(model_name, sets, args.warmup, device, mode, alpha if alpha is not None else 0.5, size,
                            var or "iir", aux)
        print(f"\n=== {model_name} [{mode}{'' if alpha is None else f' alpha {alpha} {var}'}, input {sz}]  "
              f"(peak GPU memory {mem:.2f} GiB)")
        for set_name, (conf, ms, size, ex) in res.items():
            tp = np.diag(conf)
            iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
            acc = tp.sum() / max(conf.sum(), 1)
            macc = (tp / np.maximum(conf.sum(1), 1)).mean()   # mean per-group recall
            print(f"  [{set_name}] pixel acc {100 * acc:.1f}%  mAcc {100 * macc:.1f}%  mIoU {100 * iou.mean():.1f}%  "
                  + "  ".join(f"IoU {g} {100 * v:.1f}%" for g, v in zip(GROUPS, iou)))
            print(f"  [{set_name}] flicker {100 * ex['flicker']:.2f}%  flip-flop {100 * ex['alt']:.2f}%  "
                  f"ghost {100 * ex['ghost']:.2f}%  fixed {100 * ex['fixed']:.2f}% broke {100 * ex['broke']:.2f}%  | flicker by group (share of pixels): "
                  + "  ".join(f"{g} {100 * r:.2f}% ({100 * sh:.0f}%)"
                              for g, r, sh in zip(GROUPS, ex["flicker_by_group"], ex["share_by_group"])))
            if "rgbd" in ex:
                r = ex["rgbd"]
                mean = lambda a: float(a.mean()) if len(a) else float("nan")
                print(f"  [{set_name}] rgbd: ICP accepted {100 * mean(r['icp_ok']):.0f}% of {len(r['icp_ok'])} pairs, "
                      f"{mean(r['icp_ms']):.0f} ms | geometry {mean(r['geo_ms']):.0f} ms, changed to floor/stairs "
                      f"{100 * mean(r['geo_up']):.2f}% / to obstacle {100 * mean(r['geo_down']):.2f}% of pixels")
            print(f"  [{set_name}] {len(ms)} images: mean {ms.mean():.1f} ms  median {np.median(ms):.1f}  "
                  f"p95 {np.percentile(ms, 95):.1f}  (~{1000 / ms.mean():.1f} Hz)  total {ms.sum() / 1000:.1f} s")
            rows = conf / np.maximum(conf.sum(1, keepdims=True), 1)
            print(f"  [{set_name}] ground truth -> predicted   " + "  ".join(f"{g:>8s}" for g in GROUPS))
            for g, r in zip(GROUPS, rows):
                print(f"  [{set_name}]   {g:9s}               " + "  ".join(f"{100 * v:7.1f}%" for v in r))


if __name__ == "__main__":
    main()
