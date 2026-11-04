"""Compare Mask2Former models (e.g. Swin-S vs Swin-L, COCO panoptic) on sim images with ground truth.

User request 2026-11-04: accuracy and per-image inference time on the RTX 5090. Uses m2f_test.py's
class table and segmentation (the same as m2f_worker.py feeds ViPlanner). The sim's ground truth only
has floor / stairs / wall / railing (grass is labelled floor there), so pixels are scored in three
groups -- stairs, walkable ground (floor, terrain, sidewalk, ...), obstacle (everything else, and
pixels Mask2Former leaves unlabelled, which the worker turns into "static").

Run in the mask2former_env conda env, with nothing else using the GPU for fair timing:
    python m2f_compare.py <data_dir> [<data_dir> ...] [--models a b] [--every 1] [--warmup 5]
Prints per dataset and model: pixel accuracy, IoU per group, mIoU; ms/image (mean, median, p95,
including pre/post-processing, CUDA-synchronised) and peak GPU memory.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from m2f_test import GT, WALKABLE, build_class_table, segment

GROUPS = ("stairs", "walkable", "obstacle")
GT_GROUP = {"floor": 1, "stairs": 0, "wall": 2, "railing": 2}


def load_set(data_dir, every):
    files = sorted(glob.glob(os.path.join(data_dir, "rgb", "*.png")),
                   key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))[::every]
    out = []
    for f in files:
        gt = np.asarray(Image.open(os.path.join(data_dir, "semantics", os.path.basename(f))).convert("RGB"))
        g = np.full(gt.shape[:2], 255, dtype=np.uint8)   # 255 = not one of the ground-truth colours: ignored
        for name, c in GT.items():
            g[np.all(gt == np.array(c, dtype=np.uint8), axis=-1)] = GT_GROUP[name]
        out.append((Image.open(f).convert("RGB"), g))
    return out


def evaluate(model_name, sets, warmup, device):
    proc = AutoImageProcessor.from_pretrained(model_name)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(device).eval()
    table = build_class_table({int(k): v for k, v in model.config.id2label.items()})
    # model class id + 1 -> group (index 0 = unlabelled -> obstacle, like the worker's "static")
    lut = np.full(max(table) + 2, 2, dtype=np.uint8)
    for cid, name in table.items():
        lut[cid + 1] = 0 if name == "stairs" else (1 if name in WALKABLE else 2)
    first = next(iter(sets.values()))[0][0]
    for _ in range(warmup):
        segment(model, proc, first, device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    res = {}
    for set_name, frames in sets.items():
        conf = np.zeros((3, 3), dtype=np.int64)   # [ground truth, prediction]
        times = []
        for img, g in frames:
            t0 = time.perf_counter()
            cls = segment(model, proc, img, device)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            p = lut[cls + 1]
            m = g != 255
            conf += np.bincount(3 * g[m].astype(np.int64) + p[m], minlength=9).reshape(3, 3)
        res[set_name] = (conf, np.array(times) * 1000.0, frames[0][0].size)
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
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    sets = {os.path.basename(os.path.normpath(d)): load_set(d, args.every) for d in args.data_dirs}
    for n, fr in sets.items():
        print(f"set {n}: {len(fr)} images {fr[0][0].size[0]}x{fr[0][0].size[1]}")
    for model_name in args.models:
        res, mem = evaluate(model_name, sets, args.warmup, device)
        print(f"\n=== {model_name}  (peak GPU memory {mem:.2f} GiB)")
        for set_name, (conf, ms, size) in res.items():
            tp = np.diag(conf)
            iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
            acc = tp.sum() / max(conf.sum(), 1)
            print(f"  [{set_name}] pixel acc {100 * acc:.1f}%  mIoU {100 * iou.mean():.1f}%  "
                  + "  ".join(f"IoU {g} {100 * v:.1f}%" for g, v in zip(GROUPS, iou)))
            print(f"  [{set_name}] {len(ms)} images: mean {ms.mean():.1f} ms  median {np.median(ms):.1f}  "
                  f"p95 {np.percentile(ms, 95):.1f}  (~{1000 / ms.mean():.1f} Hz)  total {ms.sum() / 1000:.1f} s")
            rows = conf / np.maximum(conf.sum(1, keepdims=True), 1)
            print(f"  [{set_name}] ground truth -> predicted   " + "  ".join(f"{g:>8s}" for g in GROUPS))
            for g, r in zip(GROUPS, rows):
                print(f"  [{set_name}]   {g:9s}               " + "  ".join(f"{100 * v:7.1f}%" for v in r))


if __name__ == "__main__":
    main()
