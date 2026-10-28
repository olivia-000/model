"""Minimal Wild Visual Navigation (WVN, Frey/Mattamala et al. RSS 2023) re-implementation, run offline on
frames recorded with VIPLANNER_SAVE_WVN=1 (explicit user request 2026-10-28: "精簡重寫，開始第 2 步").

Same structure as the original, simplified:
  1. Features: DINOv2 ViT-S/14 patch features (original: DINO ViT-S/8), averaged inside SLIC superpixels.
  2. Supervision: the robot's own future footprint (from state.npz) projected back into each image,
     occlusion-checked against that image's depth. Each footprint point carries a velocity-tracking
     score (commanded vs measured body velocity) -- walked smoothly == traversable.
  3. Online learning, causal: a frame's labels only become usable HORIZON_S after it was taken (the robot
     has to walk there first); every new frame runs a few gradient steps on a replay buffer.
  4. Model: small MLP with a traversability head and a feature-reconstruction (autoencoder) head trained
     on walked superpixels only. High reconstruction error == unlike anything walked == low confidence.
     final = traversability * confidence, so walls that were never walked come out untraversable.

No scene ground truth is used for learning; sem_truth (the aabbs semantic image) is only read for evaluation.

Run (conda env `wvn`):
  python training_data/tools/wvn_offline.py training_data/wvn/stair_usd_try1 [out_dir]
"""
import glob
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.segmentation import slic, find_boundaries
from transformers import AutoModel

# --- parameters ---
WORK_H, WORK_W = 240, 150         # superpixel / output resolution (input frames are 960x600 portrait)
DINO_H, DINO_W = 448, 280         # DINOv2 input, multiples of 14 -> 32x20 patches
N_SEGMENTS = 200                  # SLIC superpixels per frame
HORIZON_S = 8.0                   # s of future footprint projected into a frame (labels usable after this)
FOOT_SAMPLE_EVERY = 4             # use every Nth control step of the future trajectory
FOOT_RADIUS = 0.02                # m, foot frame -> contact point
OCCLUSION_TOL = 0.15              # m (+ 5% of range): projected point must match the frame's depth
TRACK_SIGMA = 0.25                # velocity-tracking error (m/s-ish) at which the score drops to exp(-0.5)
STEPS_PER_FRAME = 10
BATCH = 512
BUFFER_MAX = 30000
LR = 1e-3
CONF_K = 2.0                      # confidence: recon error this many std above the walked mean -> exp(-0.5)
CONF_SD_MIN_REL = 0.2             # floor on that std (x mean): on textureless scenes the walked superpixels
                                  # are near-identical, the std collapses and every pixel's confidence -> 0
DROP_MIN = 0.5                    # m below the feet: evaluation counts that surface as a drop-off
EVAL_MAX_RANGE = 8.0              # m, evaluation ignores pixels farther than this

COLORS = {"floor": (0, 204, 0), "stairs": (0, 153, 0), "wall": (102, 0, 204), "railing": (76, 0, 153)}


def quat_rotate_inv_xyzw(q, v):
    """Rotate v (N,3) by the inverse of quaternion q (x,y,z,w)."""
    qv, qw = -np.asarray(q[:3]), q[3]
    t = 2 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def quat_rotate_wxyz(q, v):
    qw, qv = q[0], np.asarray(q[1:])
    t = 2 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def project(points_w, cam_pos, cam_quat_xyzw, H, W, hfov_deg):
    """World points -> (u, v, depth) with camera_semantics_lab.reproject_depth_to_world's pinhole model
    (camera frame +X forward, +Y left, +Z up)."""
    fx = W / (2 * np.tan(np.radians(hfov_deg) / 2))
    p = quat_rotate_inv_xyzw(cam_quat_xyzw, points_w - cam_pos)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = W / 2.0 - fx * p[:, 1] / p[:, 0]
        v = H / 2.0 - fx * p[:, 2] / p[:, 0]
    return u, v, p[:, 0]


def tracking_scores(state):
    """Per control step: how well the measured velocity followed the command (1 == perfectly)."""
    n = len(state["step"])
    scores = np.empty(n)
    for i in range(n):
        q = state["base_quat"][i]  # wxyz
        v_body = quat_rotate_wxyz(np.array([q[0], -q[1], -q[2], -q[3]]), state["lin_vel_world"][i])
        e = np.hypot(v_body[0] - state["cmd_vx"][i], v_body[1]) + 0.3 * abs(state["ang_vel_world"][i][2] - state["cmd_wz"][i])
        scores[i] = np.exp(-0.5 * (e / TRACK_SIGMA) ** 2)
    k = 25  # ~0.5 s moving average: the gait makes instantaneous velocity noisy
    return np.convolve(scores, np.ones(k) / k, mode="same")


def footprint_points(state, scores, i0, i1):
    """Footprint samples (world xyz) + their tracking score for control steps [i0, i1): the four feet and
    the midpoints between every pair of them, each at its own height -- a flat rectangle at one ground
    height cut into the next step on stairs and read as occluded."""
    pts, lab = [], []
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    for i in range(i0, i1, FOOT_SAMPLE_EVERY):
        feet = state["foot_world"][i]
        if not np.all(np.isfinite(feet)):
            continue
        feet = feet - np.array([0.0, 0.0, FOOT_RADIUS])  # foot frame is the sphere center
        for p in list(feet) + [(feet[a] + feet[b]) / 2 for a, b in pairs]:
            pts.append(p)
            lab.append(scores[i])
    return np.asarray(pts).reshape(-1, 3), np.asarray(lab)


class WvnModel(nn.Module):
    def __init__(self, d_in=384):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.trav = nn.Linear(64, 1)
        self.dec = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, d_in))

    def forward(self, x):
        z = self.enc(x)
        return torch.sigmoid(self.trav(z)).squeeze(-1), self.dec(z)


class Dino:
    def __init__(self, device):
        self.m = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb):
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, (DINO_H, DINO_W), mode="bilinear", align_corners=False)
        out = self.m(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 1:]  # drop CLS
        f = out.reshape(1, DINO_H // 14, DINO_W // 14, -1).permute(0, 3, 1, 2)
        f = F.interpolate(f, (WORK_H, WORK_W), mode="bilinear", align_corners=False)
        return f[0].permute(1, 2, 0)  # (WORK_H, WORK_W, 384)


def segment_features(feat, seg):
    """Mean feature per superpixel -> (S, D), S == seg.max()+1."""
    s = torch.from_numpy(seg.reshape(-1)).to(feat.device).long()
    f = feat.reshape(-1, feat.shape[-1])
    n = int(s.max()) + 1
    acc = torch.zeros(n, f.shape[1], device=f.device).index_add_(0, s, f)
    cnt = torch.bincount(s, minlength=n).clamp(min=1).unsqueeze(1).float()
    return acc / cnt


def world_z(depth, cam_pos, cam_quat_xyzw, hfov_deg):
    """World height of every depth pixel (same pinhole model as project())."""
    H, W = depth.shape
    fx = W / (2 * np.tan(np.radians(hfov_deg) / 2))
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    with np.errstate(invalid="ignore"):
        p = np.stack([depth, -(us - W / 2.0) * depth / fx, -(vs - H / 2.0) * depth / fx], -1).reshape(-1, 3)
        qv, qw = np.asarray(cam_quat_xyzw[:3]), cam_quat_xyzw[3]
        tt = 2 * np.cross(qv, p)
        pw = p + qw * tt + np.cross(qv, tt) + cam_pos
    return pw[:, 2].reshape(H, W)


def auroc(pos, neg):
    """P(a random positive scores above a random negative), NaNs dropped."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = np.concatenate([pos, neg]).argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def class_masks(sem):
    return {k: np.all(sem == np.array(c, np.uint8), axis=-1) for k, c in COLORS.items()}


def colorize(x):
    """[0,1] -> red..green, NaN -> gray."""
    out = np.full(x.shape + (3,), 90, np.uint8)
    ok = np.isfinite(x)
    v = np.clip(x[ok], 0, 1)
    out[ok] = np.stack([(1 - v) * 230, v * 210, 40 + 0 * v], -1).astype(np.uint8)
    return out


def main(data_dir, out_dir):
    device = "cuda"
    torch.manual_seed(0)
    np.random.seed(0)
    dino = Dino(device)
    model = WvnModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    buf_f = torch.empty(0, 384, device=device)
    buf_y = torch.empty(0, device=device)
    rec_mu, rec_sd = None, None
    metrics = []
    summaries = {}
    ep_px = {"level": [], "drop": [], "obst": []}  # sampled final values per evaluation group

    for ep_dir in sorted(glob.glob(os.path.join(data_dir, "ep*"))):
        ep = os.path.basename(ep_dir)
        state = dict(np.load(os.path.join(ep_dir, "state.npz")))
        scores = tracking_scores(state)
        t_state = state["t"]
        frames = sorted(glob.glob(os.path.join(ep_dir, "frame_*.npz")))
        os.makedirs(os.path.join(out_dir, ep), exist_ok=True)
        writer = imageio.get_writer(os.path.join(out_dir, f"{ep}.mp4"), fps=10, macro_block_size=1)
        pending = []  # frames waiting for their footprint labels: (t, seg feats, seg, frame data)
        print(f"[wvn] {ep}: {len(frames)} frames, mean tracking score {scores.mean():.2f}")

        def label_frame(item, t_until):
            """Footprint from item's time up to t_until -> per-superpixel labels; adds them to the buffer."""
            nonlocal buf_f, buf_y
            t0, sfeat, seg, fr = item
            i0 = np.searchsorted(t_state, t0)
            i1 = np.searchsorted(t_state, min(t_until, t0 + HORIZON_S))
            pts, lab = footprint_points(state, scores, i0, i1)
            if len(pts) == 0:
                return 0
            H, W = fr["depth"].shape
            u, v, d = project(pts, fr["cam_pos"], fr["cam_quat_xyzw"], H, W, float(fr["hfov_deg"]))
            ok = (d > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            ui, vi = u[ok].astype(int), v[ok].astype(int)
            dd = fr["depth"][vi, ui]
            vis = np.abs(dd - d[ok]) < OCCLUSION_TOL + 0.05 * d[ok]
            if vis.sum() == 0:
                return 0
            su = (ui[vis] * WORK_W / W).astype(int)
            sv = (vi[vis] * WORK_H / H).astype(int)
            sid = seg[sv, su]
            ids, inv = np.unique(sid, return_inverse=True)
            y = np.bincount(inv, weights=lab[ok][vis]) / np.bincount(inv)
            cnt = np.bincount(inv)
            keep = cnt >= 2
            if keep.sum() == 0:
                return 0
            buf_f = torch.cat([buf_f, sfeat[torch.from_numpy(ids[keep]).to(device)]])[-BUFFER_MAX:]
            buf_y = torch.cat([buf_y, torch.from_numpy(y[keep]).float().to(device)])[-BUFFER_MAX:]
            return int(keep.sum())

        for fi, path in enumerate(frames):
            fr = dict(np.load(path))
            t = float(fr["t"])
            rgb = fr["rgb"]
            small = np.asarray(
                F.interpolate(torch.from_numpy(rgb).permute(2, 0, 1)[None].float(), (WORK_H, WORK_W),
                              mode="area")[0].permute(1, 2, 0).byte())
            seg = slic(small, n_segments=N_SEGMENTS, compactness=10, start_label=0)
            sfeat = segment_features(dino(rgb), seg)
            pending.append((t, sfeat, seg, {k: fr[k] for k in ("depth", "cam_pos", "cam_quat_xyzw", "hfov_deg")}))

            # causal supervision: frames at least HORIZON_S old have now had their footprint walked
            n_new = 0
            while pending and pending[0][0] + HORIZON_S <= t:
                n_new += label_frame(pending.pop(0), t)

            # online training
            if len(buf_y) >= 32:
                model.train()
                for _ in range(STEPS_PER_FRAME):
                    idx = torch.randint(0, len(buf_y), (min(BATCH, len(buf_y)),), device=device)
                    x, y = buf_f[idx], buf_y[idx]
                    p, rec = model(x)
                    rec_err = ((rec - x) ** 2).mean(-1)
                    pos = y > 0.5
                    loss = F.mse_loss(p, y) + (rec_err[pos].mean() if pos.any() else 0.0)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    _, rec = model(buf_f[buf_y > 0.5])
                    r = ((rec - buf_f[buf_y > 0.5]) ** 2).mean(-1)
                    rec_mu = float(r.mean())
                    rec_sd = max(float(r.std()), CONF_SD_MIN_REL * rec_mu) + 1e-6

            # inference on the current frame
            if rec_mu is not None:
                model.eval()
                with torch.no_grad():
                    p, rec = model(sfeat)
                    r = ((rec - sfeat) ** 2).mean(-1)
                    z = ((r - rec_mu) / (CONF_K * rec_sd)).clamp(min=0)
                    conf = torch.exp(-0.5 * z ** 2)
                trav_px = p.cpu().numpy()[seg]
                conf_px = conf.cpu().numpy()[seg]
                final_px = trav_px * conf_px
            else:
                trav_px = conf_px = final_px = np.full((WORK_H, WORK_W), np.nan)

            np.savez_compressed(os.path.join(out_dir, ep, f"trav_{fi:05d}.npz"), t=t, step=fr["step"],
                                trav=trav_px.astype(np.float16), conf=conf_px.astype(np.float16),
                                final=final_px.astype(np.float16), seg=seg.astype(np.int16))

            # evaluation against the aabbs semantic image (never used for learning)
            sem_s = np.asarray(fr["sem_truth"])[::fr["sem_truth"].shape[0] // WORK_H, ::fr["sem_truth"].shape[1] // WORK_W][:WORK_H, :WORK_W]
            m = class_masks(sem_s)
            row = {"ep": ep, "frame": fi, "t": t, "buffer": int(len(buf_y)), "new_labels": n_new}
            for k, mk in m.items():
                row[f"final_{k}"] = float(np.nanmean(final_px[mk])) if mk.any() and np.isfinite(final_px).any() else None
            walk = m["floor"] | m["stairs"]
            obst = m["wall"] | m["railing"]
            if np.isfinite(final_px).any() and walk.any() and obst.any():
                row["bal_acc"] = 0.5 * (float((final_px[walk] > 0.5).mean()) + float((final_px[obst] < 0.5).mean()))
            # drop-offs (the aabbs semantics have no "edge" class): a pixel whose surface lies more than
            # DROP_MIN below the feet is somewhere the robot would fall to, whatever its class
            feet_z = float(np.nanmin(state["foot_world"][min(np.searchsorted(t_state, t), len(t_state) - 1), :, 2]))
            dsm = np.asarray(fr["depth"])[::fr["depth"].shape[0] // WORK_H, ::fr["depth"].shape[1] // WORK_W][:WORK_H, :WORK_W]
            z = world_z(dsm, fr["cam_pos"], fr["cam_quat_xyzw"], float(fr["hfov_deg"]))
            near = np.isfinite(z) & (dsm < EVAL_MAX_RANGE)
            drop = near & (z < feet_z - DROP_MIN) & ~obst
            level = near & walk & (z >= feet_z - 0.3)
            if np.isfinite(final_px).any():
                row["final_drop"] = float(np.nanmean(final_px[drop])) if drop.any() else None
                row["final_level"] = float(np.nanmean(final_px[level])) if level.any() else None
                ep_px["level"].append(final_px[level][::5])
                ep_px["drop"].append(final_px[drop][::5])
                ep_px["obst"].append(final_px[obst & near][::5])
            metrics.append(row)

            # video: rgb + superpixel edges | trav | confidence | final | aabbs ground truth
            vis_rgb = small.copy()
            vis_rgb[find_boundaries(seg)] = (255, 255, 0)
            panels = [vis_rgb, colorize(trav_px), colorize(conf_px), colorize(final_px), sem_s]
            writer.append_data(np.concatenate([np.repeat(np.repeat(pp, 2, 0), 2, 1) for pp in panels], 1))
            if fi % 50 == 0:
                print(f"[wvn] {ep} frame {fi}/{len(frames)} buffer={len(buf_y)} bal_acc={row.get('bal_acc')}")
                if os.environ.get("WVN_DEBUG") and rec_mu is not None:
                    print(f"[wvn]   labels>0.5 {float((buf_y > 0.5).float().mean()):.2f} label mean {float(buf_y.mean()):.2f} | "
                          f"rec walked mu={rec_mu:.4f} sd={rec_sd:.4f} | this frame rec p10/50/90="
                          f"{np.percentile(r.cpu().numpy(), [10, 50, 90]).round(4)} conf mean {float(conf.mean()):.2f}")

        while pending:  # end of episode: label the remaining frames with what was walked
            label_frame(pending.pop(0), np.inf)
        writer.close()
        pos = np.concatenate(ep_px["level"]) if ep_px["level"] else np.empty(0)
        summaries[ep] = {"reached": bool(state.get("reached", False)),
                         **{f"auroc_level_vs_{k}": auroc(pos, np.concatenate(ep_px[k])) if ep_px[k] else None
                            for k in ("drop", "obst")}}
        ep_px = {"level": [], "drop": [], "obst": []}

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f)
    for ep in sorted({r["ep"] for r in metrics}):
        rows = [r for r in metrics if r["ep"] == ep]
        summ = {k: np.mean([r[k] for r in rows if r.get(k) is not None] or [np.nan]) for k in
                ("final_floor", "final_stairs", "final_wall", "final_railing", "final_level", "final_drop")}
        summ.update({k: v for k, v in summaries[ep].items() if k != "reached"})
        print(f"[wvn] {ep} (reached={summaries[ep]['reached']}) summary: "
              + " ".join(f"{k}={v:.2f}" if v is not None else f"{k}=n/a" for k, v in summ.items()))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summaries, f, indent=1)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))


if __name__ == "__main__":
    data = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else data.rstrip("/") + "_out"
    os.makedirs(out, exist_ok=True)
    main(data, out)
