"""Depth help for Mask2Former's semantics, front camera only (user plan 2026-11-25):

C  GeometryPrior -- per frame. isaac_sim_bridge/geometric_semantic_v2.classify() labels every depth pixel
   floor / stairs / obstacle from geometry (gravity-aligned heights, flood fill from the feet). Its two
   inputs come from the robot itself: the camera's attitude from the IMU (base orientation x camera mount)
   and the camera height above the feet from leg FK (leg_odometry.LegKinematics on the URDF, the foot
   mesh's lowest point along gravity, the leg odometry's planted feet). Mask2Former stays the source of the
   semantics; the geometry only corrects it where the two clearly disagree:
     up    M2F obstacle, geometry reached it from the feet as floor / stairs -> geometry's group
           (the persistent errors: stairs -> wall 29%, walkable -> obstacle 39%, Swin-S live 2026-11-11)
     both  up, plus M2F walkable / stairs on a surface the geometry sees > TALL_Z above the feet -> obstacle
     uph / bothh  the same, but floor / stairs corrections on horizontal surfaces only
     uphr  uph, plus M2F obstacle on a stair riser (riser_mask: vertical faces at most a step tall whose tops
           climb a step per tread depth away from the camera) -> stairs (2026-11-26: the last steps up to a
           landing are above the camera, only their risers are visible and uph never touched them)
     soft scores x INCOMPATIBLE where the geometry rules a group out, then renormalised

A1 DepthICP + DepthReprojectionFusion -- temporal smoothing aligned by depth instead of optical flow
   (DIS flow fails on the sim's textureless walls, 2026-11-06). The relative camera pose between two frames
   comes from point-to-plane ICP on the two depth images themselves -- no odometry, nothing accumulated;
   a rejected ICP (few inliers, large residual) drops the history. Offline (2026-11-25) ICP aligned the two
   depth images to a median 0.1-0.2 cm where the recorded "true" poses left 1.8-3.3 cm (the image lags its
   pose by a few control steps), so the truth is a comparison, not an upper bound.
   The previous frame's scores are warped backward: each current pixel's 3D point is moved into the previous
   camera and samples it there; where the previous depth disagrees (occlusion, newly visible) or there is
   no depth, the current frame is used alone.

Score maps are [V, H, W] torch tensors over m2f_compare's groups (stairs, walkable, obstacle).
Depth: (H, W) float32 metres, distance to the image plane; camera axes +X forward / +Y left / +Z up
(geometric_semantic_v2.depth_to_points), poses as camera_extrinsic.txt (x y z qx qy qz qw).
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac_sim_bridge"))
import geometric_semantic_v2 as gs  # noqa: E402
from leg_odometry import LegKinematics, load_stl_vertices  # noqa: E402

G_STAIRS, G_WALK, G_OBST = 0, 1, 2
GEO_TO_GROUP = np.array([G_OBST, G_WALK, G_STAIRS])   # indexed by gs.CLS_OBSTACLE / CLS_FLOOR / CLS_STAIRS
TALL_Z = 0.30          # m above the feet: a surface this high is not stepped onto (> STEP_MAX + margin)
INCOMPATIBLE = 0.3     # soft: score multiplier for a group the geometry rules out


def quat_wxyz_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul_wxyz(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def pose_matrix(ext_row):
    """camera_extrinsic.txt row (x y z qx qy qz qw) -> 4x4 world <- camera."""
    x, y, z, qx, qy, qz, qw = ext_row
    M = np.eye(4)
    M[:3, :3] = quat_wxyz_to_matrix((qw, qx, qy, qz))
    M[:3, 3] = (x, y, z)
    return M


class GeometryPrior:
    """class_group / group_target (m2f_worker.py, 2026-11-25): score channels are ViPlanner classes instead of
    the three groups -- class_group[c] = group of channel c, group_target[g] = the channel a correction to group g
    writes (floor / stairs / wall). urdf None: no camera_inputs(), the caller has the camera height already."""

    def __init__(self, urdf, foot_meshes, cam_local_pos, cam_local_quat_wxyz, hfov=87.0, variant="up",
                 min_range=0.35, class_group=None, group_target=None):
        self.kin = LegKinematics(urdf) if urdf else None
        self.foot_verts = [load_stl_vertices(m) for m in foot_meshes] if (urdf and foot_meshes) else None
        self.cam_local_pos = None if cam_local_pos is None else np.asarray(cam_local_pos, dtype=np.float64)
        self.cam_local_quat = None if cam_local_quat_wxyz is None else np.asarray(cam_local_quat_wxyz, dtype=np.float64)
        self.hfov, self.variant, self.min_range = hfov, variant, min_range
        self.class_group = torch.as_tensor(np.arange(3) if class_group is None else np.asarray(class_group), dtype=torch.long)
        self.group_target = torch.as_tensor(np.arange(3) if group_target is None else np.asarray(group_target), dtype=torch.long)
        self.last = {}

    def camera_inputs(self, dof_pos, base_quat_wxyz, planted):
        """-> (camera attitude xyzw, camera height above the feet along gravity). IMU + leg FK only."""
        Rb = quat_wxyz_to_matrix(base_quat_wxyz)
        g = Rb.T @ np.array([0.0, 0.0, -1.0])          # gravity in the base frame (IMU)
        p = self.kin.feet(dof_pos)
        if self.foot_verts is not None:                # lowest mesh point along gravity = ground contact
            R = self.kin.foot_rotations(dof_pos)
            p = np.array([p[k] + R[k] @ V[np.argmax(V @ (R[k].T @ g))] for k, V in enumerate(self.foot_verts)])
        below = p @ g                                  # each foot's contact below the base (leg_odometry's h = -below)
        use = np.asarray(planted, dtype=bool)
        if not use.any():                              # no planted foot: the lowest ones
            use = below >= below.max() - 0.03
        cam_h = float(-(self.cam_local_pos @ g) + np.median(below[use]))
        q = quat_mul_wxyz(base_quat_wxyz, self.cam_local_quat)
        return np.array([q[1], q[2], q[3], q[0]]), cam_h

    @torch.no_grad()
    def __call__(self, score, depth, cam_quat_xyzw, cam_h):
        cls, rel = gs.classify(depth, cam_quat_xyzw, cam_h, self.hfov, min_range=self.min_range)
        geo = torch.from_numpy(GEO_TO_GROUP[cls]).to(score.device)
        with np.errstate(invalid="ignore"):
            valid = np.isfinite(depth) & (depth > self.min_range) & (depth <= gs.MAX_RANGE)
        tall = torch.from_numpy(valid & (np.nan_to_num(rel[..., 2], nan=-1.0) > TALL_Z)).to(score.device)
        cg, gt = self.class_group.to(score.device), self.group_target.to(score.device)
        m2f = cg[score.argmax(0)]                                     # Mask2Former's group per pixel
        onehot = F.one_hot(gt[geo.long()], score.shape[0]).permute(2, 0, 1).to(score)
        out = score.clone()
        if self.variant in ("up", "uph", "uphr", "both", "bothh"):
            up = (m2f == G_OBST) & (geo != G_OBST)
            if self.variant in ("uph", "uphr", "bothh"):
                # horizontal surfaces only (2026-11-25, 3F proprio set): on vertical faces classify()'s
                # "faces belong to the stairs" turned 230k ground-truth wall pixels into stairs for 150k riser
                # pixels fixed; on treads / floors nearly every change was right
                hz = _horizontal(rel)
                up &= torch.from_numpy(hz).to(score.device)
            out = torch.where(up[None], onehot, out)
            if self.variant == "uphr":
                riser = torch.from_numpy(riser_mask(rel, valid, hz)).to(score.device) & (m2f == G_OBST)
                out[:, riser] = F.one_hot(gt[G_STAIRS], score.shape[0]).to(score)[:, None]
                up = up | riser
            n_down = 0
            if self.variant.startswith("both"):
                down = (m2f != G_OBST) & (geo == G_OBST) & tall
                out[:, down] = F.one_hot(gt[G_OBST], score.shape[0]).to(score)[:, None]
                n_down = int(down.sum())
            self.last = {"up": float(up.float().mean()), "down": n_down / up.numel()}
        elif self.variant == "soft":
            w = torch.ones_like(score)
            ob = (geo == G_OBST) & tall                                  # high surface: not walkable / stairs
            for c in range(score.shape[0]):
                w[c][(geo != G_OBST) if int(cg[c]) == G_OBST else ob] = INCOMPATIBLE   # reached from the feet: not an obstacle
            out = score * w
            out = out / out.sum(0, keepdim=True).clamp_min(1e-6)
            self.last = {"changed": float((cg[out.argmax(0)] != m2f).float().mean())}
        else:
            raise ValueError(f"unknown geometry variant {self.variant!r}")
        return out


def _horizontal(rel):
    """(H, W) bool: gravity-aligned points whose surface normal is near vertical (as classify's own test)."""
    k = gs.NORMAL_STEP
    out = np.zeros(rel.shape[:2], dtype=bool)
    n = np.cross(rel[k:-k, 2 * k:] - rel[k:-k, :-2 * k], rel[2 * k:, k:-k] - rel[:-2 * k, k:-k])
    with np.errstate(invalid="ignore", divide="ignore"):
        out[k:-k, k:-k] = np.abs(n[..., 2]) / np.linalg.norm(n, axis=-1) > gs.HORIZ_MIN
    return out


def riser_mask(rel, valid, hz, cell=0.05, ext=(0.03, 0.22), step=(0.10, 0.24), run=(0.12, 0.45), recede=0.08,
               top_rows=3):
    """(H, W) bool: vertical pixels on a stair riser (2026-11-26, user: the last steps up to a landing come out
    wall). Vertical points go into CELL-sized gravity-aligned columns; a column whose vertical extent is at most
    a step (ext) is a riser candidate -- a wall rises higher. Columns cut by the image's top edge (top_rows)
    have an unknown height and are skipped (a close wall seen only at its base). Two candidates are linked when
    the farther one's top is one step (step) higher, a tread depth (run) away and farther from the camera
    (recede); a candidate is a riser when it is in a chain of three: it has risers both above and below, or is
    linked to one that has. Tops, not bottoms: seen from below, each step hides the lower part of the riser
    behind it, but every riser's top edge (the tread height) stays visible.
    3F proprio set, every 4th frame, M2F-obstacle pixels this turns into stairs: 701k ground-truth stairs
    (52% of the vertical stairs-as-obstacle) vs 35k wall, 56k railing, 77k floor (mostly the landing's front
    face, still walkable)."""
    steep = valid & ~hz
    out = np.zeros(valid.shape, dtype=bool)
    if steep.sum() < 50:
        return out
    rows = np.nonzero(steep)[0]
    p = rel[steep].astype(np.float32)
    ij = np.floor(p[:, :2] / cell).astype(np.int64)
    uk, inv = np.unique(ij[:, 0] * 100003 + ij[:, 1], return_inverse=True)
    n = len(uk)
    zmin = np.full(n, np.inf, dtype=np.float32)
    zmax = np.full(n, -np.inf, dtype=np.float32)
    vmin = np.full(n, rel.shape[0], dtype=np.int64)
    np.minimum.at(zmin, inv, p[:, 2])
    np.maximum.at(zmax, inv, p[:, 2])
    np.minimum.at(vmin, inv, rows)
    xy = np.zeros((n, 2), dtype=np.float32)
    np.add.at(xy, inv, p[:, :2])
    xy /= np.bincount(inv, minlength=n)[:, None]
    e = zmax - zmin
    cand = np.nonzero((e >= ext[0]) & (e <= ext[1]) & (vmin >= top_rows))[0]
    if len(cand) < 3:
        return out
    pairs = cKDTree(xy[cand]).query_pairs(run[1], output_type="ndarray")
    if len(pairs) == 0:
        return out
    a, b = cand[pairs[:, 0]], cand[pairs[:, 1]]
    lo = np.where(zmax[a] <= zmax[b], a, b)
    hi = np.where(zmax[a] <= zmax[b], b, a)
    dz = zmax[hi] - zmax[lo]
    rng = np.linalg.norm(xy, axis=1)
    link = ((dz >= step[0]) & (dz <= step[1]) & (np.linalg.norm(xy[hi] - xy[lo], axis=1) >= run[0])
            & (rng[hi] >= rng[lo] + recede))
    lo, hi = lo[link], hi[link]
    above = np.zeros(n, dtype=bool)
    below = np.zeros(n, dtype=bool)
    above[lo] = True
    below[hi] = True
    core = above & below
    ok = core.copy()
    ok[lo[core[hi]]] = True
    ok[hi[core[lo]]] = True
    out[steep] = ok[inv]
    return out


def _points(depth, hfov, max_range):
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(depth) & (depth > 0.2) & (depth < max_range)
    return gs.depth_to_points(np.where(valid, depth, 0.0).astype(np.float32), hfov), valid


def _normals(P, valid, k=1):
    """(h, w, 3) normals of a point grid from neighbours k apart; valid only where all four are valid and close."""
    n = np.zeros_like(P)
    ok = np.zeros(valid.shape, dtype=bool)
    dx = P[k:-k, 2 * k:] - P[k:-k, :-2 * k]
    dy = P[2 * k:, k:-k] - P[:-2 * k, k:-k]
    c = np.cross(dx, dy)
    ln = np.linalg.norm(c, axis=-1)
    z = P[k:-k, k:-k, 0]
    v = (valid[k:-k, 2 * k:] & valid[k:-k, :-2 * k] & valid[2 * k:, k:-k] & valid[:-2 * k, k:-k] & (ln > 1e-9)
         & (np.linalg.norm(dx, axis=-1) < 0.1 * z + 0.05) & (np.linalg.norm(dy, axis=-1) < 0.1 * z + 0.05))
    n[k:-k, k:-k] = c / np.maximum(ln, 1e-9)[..., None]
    ok[k:-k, k:-k] = v
    return n, ok


def _exp_se3(x):
    """[wx wy wz tx ty tz] -> 4x4 (rotation by Rodrigues, translation as is -- small steps)."""
    w, t = x[:3], x[3:]
    a = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    R = np.eye(3) + (np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K if a > 1e-12 else K)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


class DepthICP:
    """Relative pose cur <- prev from two depth images: projective-association point-to-plane ICP, coarse to
    fine (strides), Huber weights. Result rejected when few source points find a partner, the residual is
    large, or the translation is badly constrained (smallest / largest eigenvalue of its Hessian block)."""

    def __init__(self, hfov=87.0, strides=(8, 4), iters=(12, 8), max_dist=(0.3, 0.12), max_range=6.0,
                 huber=0.02, min_inlier=0.25, max_rms=0.02, min_cond=0.0):
        # gates from the 2026-11-25 test sets: badly aligned pairs (< 60% of points within 5 cm) had inlier
        # 0.14-0.24 and rms 0.8-3.6 cm; cond (translation degeneracy) is reported only -- it was 0.001-0.002 on
        # well-aligned flat outdoor ground and would have rejected most of the U-shape set
        self.hfov, self.strides, self.iters, self.max_dist = hfov, strides, iters, max_dist
        self.max_range, self.huber = max_range, huber
        self.min_inlier, self.max_rms, self.min_cond = min_inlier, max_rms, min_cond
        self.vel = np.eye(4)   # last accepted relative motion: constant-velocity initial guess

    def reset(self):
        self.vel = np.eye(4)

    def __call__(self, prev_depth, cur_depth):
        """-> (4x4 cur <- prev or None if rejected, info dict)."""
        H, W = cur_depth.shape
        fx = W / (2 * np.tan(np.radians(self.hfov) / 2))
        Pp, vp = _points(prev_depth, self.hfov, self.max_range)
        Pc, vc = _points(cur_depth, self.hfov, self.max_range)
        T = self.vel.copy()
        info = {"ok": False, "inlier": 0.0, "rms": np.inf, "cond": 0.0}
        for s, n_it, md in zip(self.strides, self.iters, self.max_dist):
            src = Pp[::s, ::s][vp[::s, ::s]]
            dst, dvalid = Pc[::s, ::s], vc[::s, ::s]
            nrm, nok = _normals(dst, dvalid)
            h, w = dvalid.shape
            for _ in range(n_it):
                q = src @ T[:3, :3].T + T[:3, 3]
                front = q[:, 0] > 0.2
                with np.errstate(divide="ignore", invalid="ignore"):
                    iu = np.round((W / 2 - fx * q[:, 1] / q[:, 0]) / s).astype(np.int64)
                    iv = np.round((H / 2 - fx * q[:, 2] / q[:, 0]) / s).astype(np.int64)
                m = front & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
                iu, iv = np.where(m, iu, 0), np.where(m, iv, 0)
                m &= nok[iv, iu]
                c, nn = dst[iv, iu], nrm[iv, iu]
                m &= np.linalg.norm(q - c, axis=1) < md
                if m.sum() < 50:
                    return None, info
                qm, nm = q[m], nn[m]
                r = np.einsum("ij,ij->i", nm, qm - c[m])
                wgt = np.where(np.abs(r) < self.huber, 1.0, self.huber / np.maximum(np.abs(r), 1e-9))
                J = np.hstack([np.cross(qm, nm), nm])
                Hs = J.T @ (J * wgt[:, None])
                dx = np.linalg.solve(Hs + 1e-9 * np.eye(6), -J.T @ (wgt * r))
                T = _exp_se3(dx) @ T
                if np.linalg.norm(dx) < 1e-5:
                    break
        ev = np.linalg.eigvalsh(Hs[3:, 3:])
        info = {"inlier": float(m.sum() / max(len(src), 1)), "rms": float(np.sqrt(np.mean(r * r))),
                "cond": float(ev[0] / max(ev[-1], 1e-12))}
        info["ok"] = info["inlier"] >= self.min_inlier and info["rms"] <= self.max_rms and info["cond"] >= self.min_cond
        if not info["ok"]:
            return None, info
        self.vel = T
        return T, info


class DepthReprojectionFusion:
    """fused = a * current + (1 - a) * previous warped by depth + relative pose, where the previous depth agrees.
    history "fir": the previous frame's own scores (as the live pixel FIR), "iir": its fused output."""

    def __init__(self, base_alpha=0.5, hfov=87.0, history="fir", depth_tol=0.05, depth_rel=0.03, max_range=8.0):
        self.alpha, self.hfov, self.history = base_alpha, hfov, history
        self.depth_tol, self.depth_rel, self.max_range = depth_tol, depth_rel, max_range
        self.reset()

    def reset(self):
        self.prev_score = self.prev_depth = None
        self.last = {"trust": 0.0, "mag": None}

    @torch.no_grad()
    def __call__(self, score, depth, T_cur_prev):
        """T_cur_prev: 4x4 cur <- prev, or None (no trusted alignment: drop the history)."""
        H, W = score.shape[1:]
        raw = score
        self.last = {"trust": 0.0, "mag": None}
        if T_cur_prev is not None and self.prev_score is not None and self.prev_score.shape == score.shape:
            fx = W / (2 * np.tan(np.radians(self.hfov) / 2))
            P, valid = _points(depth, self.hfov, self.max_range)
            Tpc = np.linalg.inv(T_cur_prev)
            q = P @ Tpc[:3, :3].T.astype(np.float32) + Tpc[:3, 3].astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                u = W / 2 - fx * q[..., 1] / q[..., 0]
                v = H / 2 - fx * q[..., 2] / q[..., 0]
            inb = valid & (q[..., 0] > 0.2) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
            ui = np.clip(np.round(np.nan_to_num(u)), 0, W - 1).astype(np.int64)
            vi = np.clip(np.round(np.nan_to_num(v)), 0, H - 1).astype(np.int64)
            zp = self.prev_depth[vi, ui]
            with np.errstate(invalid="ignore"):
                trust = inb & np.isfinite(zp) & (np.abs(zp - q[..., 0]) < np.maximum(self.depth_tol, self.depth_rel * q[..., 0]))
            gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            self.last = {"trust": float(trust.mean()),
                         "mag": np.where(trust, np.hypot(np.nan_to_num(u) - gx, np.nan_to_num(v) - gy), 0.0) / 2.0}
            grid = torch.from_numpy(np.stack((np.nan_to_num(u) / (W - 1) * 2 - 1, np.nan_to_num(v) / (H - 1) * 2 - 1), -1)
                                    .astype(np.float32)).to(score)[None]
            warped = F.grid_sample(self.prev_score[None], grid, align_corners=True, padding_mode="border")[0]
            hist = torch.from_numpy(trust.astype(np.float32)).to(score) * (1 - self.alpha)
            score = (1 - hist) * score + hist * warped
        self.prev_depth = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
        self.prev_score = raw if self.history == "fir" else score
        return score
