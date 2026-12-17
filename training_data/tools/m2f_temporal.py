"""Motion-compensated temporal fusion of Mask2Former class scores (m2f_worker.py --temporal).

User request 2026-11-05: the class map flickers from frame to frame while the dog walks. A plain EMA
smears (the same pixel sees different things in consecutive frames), so the previous frame's fused
scores are first warped onto the current frame with DIS optical flow (CPU, a few ms at half
resolution), then blended:
    fused = a * current + (1 - a) * warped_previous
  a      base_alpha, scaled by the frame's sharpness relative to the last 30 frames (a blurred frame
         leans on the history), clipped to [0.15, 0.9]
  a = 1  where the warped previous image differs from the current one by > diff_thresh grey levels
         (occlusion, things entering the view, flow failure) -> no smearing there
The history is dropped after a time gap (episode reset) or when most of the frame fails the check
(teleport). Scores are per-pixel probabilities over ViPlanner classes (vip_scores), so the argmax of
the fused map is directly the class-ID map the worker returns.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def class_matrix(lut, n_vip, device):
    """lut[cid + 1] = ViPlanner ID (as in m2f_worker) -> [K, V] one-hot matrix summing model classes into
    ViPlanner classes."""
    m = torch.zeros(len(lut) - 1, n_vip, device=device)
    m[torch.arange(len(lut) - 1), torch.as_tensor(lut[1:].astype(np.int64))] = 1.0
    return m


@torch.no_grad()
def query_outputs(model, proc, img, device):
    """One forward pass -> per-query (embedding [Q, C], class probabilities incl. "no object" [Q, K+1],
    mask probabilities [Q, h, w])."""
    out = model(**proc(images=img, return_tensors="pt").to(device))
    return (out.transformer_decoder_last_hidden_state[0], out.class_queries_logits[0].softmax(-1),
            out.masks_queries_logits[0].sigmoid())


def compose_scores(cls, masks, cls_to_vip, size):
    """Per-query class probabilities [Q, K+1] x masks [Q, h, w] -> [V, H, W] ViPlanner-class probabilities
    at size (W, H), as post_process_semantic_segmentation (the last class = "no object" is dropped)."""
    s = torch.einsum("qk,qhw->khw", cls[:, :-1], masks)
    s = torch.einsum("khw,kv->vhw", s, cls_to_vip[:s.shape[0]])
    s = F.interpolate(s[None], size=size[::-1], mode="bilinear", align_corners=False)[0]
    return s / s.sum(0, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def vip_scores(model, proc, img, cls_to_vip, device):
    """Semantic inference (as post_process_semantic_segmentation, same single forward pass) summed into
    ViPlanner classes: [V, H, W] per-pixel probabilities at the image size."""
    _, cls, masks = query_outputs(model, proc, img, device)
    return compose_scores(cls, masks, cls_to_vip, img.size)


class QuerySmoothing:
    """Query-level temporal smoothing (user request 2026-11-10; the MinVIS idea: Mask2Former's decoder
    query embeddings of the same object stay similar from frame to frame). Each frame's queries are
    matched to the previous frame's by Hungarian assignment on embedding cosine similarity
    (match="index": query i <-> query i, no matching), and only the per-query CLASS distribution is
    smoothed:  cls = alpha * cls_now + (1 - alpha) * cls_prev[matched]  where similarity >= sim_thresh.
    The masks stay the current frame's own, so nothing is warped -- no optical flow, no ghost trails, and
    it works on textureless surfaces where the flow fails. Fixes a query whose class wavers (stairs <->
    wall on the same mask); does not move a mask boundary that wavers."""

    def __init__(self, alpha=0.5, sim_thresh=0.5, match="emb", reset_gap=1.0):
        self.alpha, self.sim_thresh, self.match, self.reset_gap = alpha, sim_thresh, match, reset_gap
        self.prev_emb = self.prev_cls = self.prev_t = None
        self.last = {}   # matched fraction / mean similarity of the matched queries

    def reset(self):
        self.prev_emb = self.prev_cls = self.prev_t = None

    @torch.no_grad()
    def __call__(self, emb, cls, t):
        """emb [Q, C], cls [Q, K+1] (query_outputs); t: seconds. Returns the smoothed cls."""
        if self.prev_t is not None and t - self.prev_t > self.reset_gap:
            self.reset()
        e = F.normalize(emb, dim=-1)
        self.last = {"matched": 0.0, "sim": 0.0}
        out = cls
        if self.prev_emb is not None:
            sim = e @ self.prev_emb.T                                         # [Q now, Q prev]
            if self.match == "index":
                j = torch.arange(len(e), device=e.device)
            else:
                from scipy.optimize import linear_sum_assignment
                r, c = linear_sum_assignment(-sim.float().cpu().numpy())
                j = torch.empty(len(e), dtype=torch.long, device=e.device)
                j[torch.as_tensor(r, device=e.device)] = torch.as_tensor(c, device=e.device)
            s = sim[torch.arange(len(e), device=e.device), j]
            ok = (s >= self.sim_thresh).to(cls.dtype)[:, None]
            out = cls - ok * (1 - self.alpha) * (cls - self.prev_cls[j])
            self.last = {"matched": float(ok.mean()), "sim": float(s[ok[:, 0] > 0].mean()) if ok.any() else 0.0}
        self.prev_emb, self.prev_cls, self.prev_t = e, out, t
        return out


class MotionCompensatedFusion:
    """Defaults = the 2026-11-05 version (IIR history, brightness check). Options from the CARLAtoreal-based
    notes the user brought on 2026-11-06 (its stabilize_frames_v2 / class_deshimmer / pix2pixHD temporal loss):
      history="fir"   history = previous frame's RAW scores, not the fused output: a flow error lives one
                      frame instead of being re-warped for ~1/alpha frames (ghost trails)
      check="fb"      trust from forward-backward flow consistency (there and back must return home)
                      instead of the brightness difference, which misses flow matched onto a look-alike
                      surface (blank walls)
      motion_ref      px (at flow resolution): fast-moving pixels (foot impact) get less history
      tex_thresh      texture gate: no history at edges next to textureless regions, where flow is
                      invented and drags labels across
      class_weight    [V] tensor: history multiplier per class (of the current frame's top class)
    The brightness check still decides when to drop the history altogether (teleport / reset)."""

    def __init__(self, base_alpha=0.5, diff_thresh=30.0, reset_gap=1.0, reset_bad=0.5, history="iir",
                 check="photo", fb_thresh=1.5, motion_ref=None, tex_thresh=None, class_weight=None):
        self.base_alpha, self.diff_thresh = base_alpha, diff_thresh
        self.reset_gap, self.reset_bad = reset_gap, reset_bad
        self.history, self.check, self.fb_thresh = history, check, fb_thresh
        self.motion_ref, self.tex_thresh, self.class_weight = motion_ref, tex_thresh, class_weight
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.prev_gray = self.prev_score = self.prev_t = None
        self.sharp_hist = []
        self.last = {}   # alpha / untrusted fraction / flow magnitude of the last frame

    def reset(self):
        self.prev_gray = self.prev_score = self.prev_t = None

    @torch.no_grad()
    def __call__(self, score, rgb, t):
        """score: [V, H, W] probabilities (torch); rgb: H x W x 3 uint8; t: seconds. Returns fused score."""
        H, W = score.shape[1:]
        raw = score
        small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        sharp = cv2.Laplacian(small, cv2.CV_64F).var()
        self.sharp_hist = (self.sharp_hist + [sharp])[-30:]
        alpha = float(np.clip(self.base_alpha * sharp / (np.median(self.sharp_hist) + 1e-6), 0.15, 0.9))
        if self.prev_t is not None and (t - self.prev_t > self.reset_gap or self.prev_score.shape != score.shape):
            self.reset()
        self.last = {"alpha": alpha, "bad": 1.0, "mag": None}
        if self.prev_score is not None:
            # flow[y, x] = where the current pixel (x, y) was in the previous frame
            flow = self.dis.calc(small, self.prev_gray, None)
            h, w = small.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            remap = lambda img: cv2.remap(img, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)
            photo_bad = np.abs(remap(self.prev_gray).astype(np.float32) - small) > self.diff_thresh
            if self.check == "fb":
                back = self.dis.calc(self.prev_gray, small, None)
                err = np.hypot(flow[..., 0] + remap(back[..., 0]), flow[..., 1] + remap(back[..., 1]))
                trust = np.clip(1.0 - err / self.fb_thresh, 0.0, 1.0)
            else:
                trust = (~photo_bad).astype(np.float32)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            if self.motion_ref:
                trust *= np.clip(1.0 - mag / self.motion_ref, 0.0, 1.0)
            if self.tex_thresh:
                tex = cv2.blur(np.abs(cv2.Sobel(small, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(small, cv2.CV_32F, 0, 1)), (9, 9))
                flat = (tex < self.tex_thresh).astype(np.float32)
                trust *= 1.0 - cv2.dilate(flat, np.ones((7, 7), np.uint8)) * (1.0 - flat)
            self.last["bad"] = float((trust < 0.5).mean())
            self.last["mag"] = mag
            if float(photo_bad.mean()) < self.reset_bad:
                f = torch.from_numpy(flow).to(score.device).permute(2, 0, 1)[None]
                f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)[0] * (W / w)
                gy, gx = torch.meshgrid(torch.arange(H, device=score.device, dtype=score.dtype),
                                        torch.arange(W, device=score.device, dtype=score.dtype), indexing="ij")
                grid = torch.stack(((gx + f[0]) / (W - 1) * 2 - 1, (gy + f[1]) / (H - 1) * 2 - 1), -1)[None]
                warped = F.grid_sample(self.prev_score[None], grid, align_corners=True, padding_mode="border")[0]
                hist = torch.from_numpy(cv2.resize(trust, (W, H), interpolation=cv2.INTER_LINEAR)).to(score) * (1 - alpha)
                if self.class_weight is not None:
                    hist = hist * self.class_weight.to(score)[score.argmax(0)]
                score = (1 - hist) * score + hist * warped
        self.prev_gray, self.prev_t = small, t
        self.prev_score = raw if self.history == "fir" else score
        return score
