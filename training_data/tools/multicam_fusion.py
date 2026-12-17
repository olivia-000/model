"""Multi-camera 3D semantic fusion (user request 2026-11-17), shared by the offline training-set builder
(build_multicam_dataset.py) and the online ROS node, so training and simulation see the same fusion.

Every camera (front, front-bottom, left-bottom, right-bottom of viplanner2/"cameras 1.xacro") turns its
Mask2Former class image + depth into world points with a class each (backproject); all of them go into one
voxel map (SemanticVoxelMap.integrate) that keeps, per voxel, the mean position of its points and class
votes; the map is then rendered into cam_front (SemanticVoxelMap.render) as the depth + class image
ViPlanner takes -- the whole depth image comes from the map (user choice 2026-11-17), not only the holes.

Conventions (as camera_semantics_lab.reproject_depth_to_world and the simulator's /camera/pose):
camera axes +X forward / +Y left / +Z up, pinhole fx = fy = W / (2 tan(hfov/2)), cx = W/2, cy = H/2, depth =
distance to the image plane, quaternions x, y, z, w. Numpy only (runs in foxy's python3 and in conda envs).
"""
import numpy as np

_OFF = 1 << 20   # voxel index offset, keys pack three 21-bit indices
NO_CLASS = 255


def quat_rotate(q_xyzw, p):
    """Rotate (N,3) points by quaternion x, y, z, w."""
    qv = np.asarray(q_xyzw[:3], dtype=np.float32)
    t = 2 * np.cross(qv, p)
    return p + q_xyzw[3] * t + np.cross(qv, t)


def backproject(depth, ids, pos, q_xyzw, hfov_deg, stride=2):
    """Depth (H,W) + class IDs (H,W) of one camera -> world points (N,3) and their classes (N,),
    every `stride`-th pixel; pixels without depth (inf / 0) are dropped. ids=None (geometry first, classes
    still being segmented): returns the pixel mask instead of the classes -- ids[::stride, ::stride][mask] later."""
    H, W = depth.shape
    fx = W / (2 * np.tan(np.radians(hfov_deg) / 2))
    vs, us = np.mgrid[0:H:stride, 0:W:stride].astype(np.float32)
    d = depth[::stride, ::stride]
    ok = np.isfinite(d) & (d > 0)
    d = d[ok]
    p = np.stack([d, -(us[ok] - W / 2.0) * d / fx, -(vs[ok] - H / 2.0) * d / fx], axis=-1)
    p = quat_rotate(q_xyzw, p) + np.asarray(pos, dtype=np.float32)
    return p.astype(np.float32), (ok if ids is None else ids[::stride, ::stride][ok])


class SemanticVoxelMap:
    """Sparse voxel map: per voxel the running mean of its points (for depth) and class votes.
    Point weights and votes are both capped at `cap` (older observations fade past it)."""

    def __init__(self, voxel=0.05, n_classes=34, cap=60.0):
        self.voxel, self.n_classes, self.cap = voxel, n_classes, cap
        self.reset()

    def reset(self):
        self.index = {}
        self.n = 0
        self.votes = np.zeros((1 << 16, self.n_classes), dtype=np.float32)
        self.xyz = np.zeros((1 << 16, 3), dtype=np.float32)   # mean point
        self.w = np.zeros(1 << 16, dtype=np.float32)          # point weight behind the mean

    def _rows(self, keys):
        rows = np.fromiter((self.index.get(k, -1) for k in keys.tolist()), dtype=np.int64, count=len(keys))
        new = np.nonzero(rows < 0)[0]
        if len(new):
            if self.n + len(new) > len(self.w):
                size = max(2 * len(self.w), self.n + len(new))
                for name in ("votes", "xyz", "w"):
                    old = getattr(self, name)
                    grown = np.zeros((size,) + old.shape[1:], dtype=np.float32)
                    grown[:self.n] = old[:self.n]
                    setattr(self, name, grown)
            rows[new] = np.arange(self.n, self.n + len(new))
            self.index.update(zip(keys[new].tolist(), rows[new].tolist()))
            self.n += len(new)
        return rows

    def integrate(self, pts, cls, weight=1.0):
        """Add world points (N,3) with class IDs (N,); IDs >= n_classes add geometry but no vote."""
        g = self.integrate_geometry(pts, weight)
        if g is not None:
            self.add_votes(g, cls, weight)

    def integrate_geometry(self, pts, weight=1.0):
        """Geometry half of integrate(): voxel mean positions only, no classes needed -- runs while the
        segmentation of the same frame is still on the GPU. Returns the handle add_votes() needs."""
        if len(pts) == 0:
            return None
        vi = np.floor(pts / self.voxel).astype(np.int64) + _OFF
        keys = (vi[:, 0] << 42) | (vi[:, 1] << 21) | vi[:, 2]
        ukeys, inv = np.unique(keys, return_inverse=True)
        rows = self._rows(ukeys)
        m = len(ukeys)
        cnt = np.bincount(inv, minlength=m).astype(np.float32) * weight
        psum = np.stack([np.bincount(inv, weights=pts[:, k], minlength=m) for k in range(3)], axis=-1) * weight
        w_old = self.w[rows]
        w_new = w_old + cnt
        self.xyz[rows] = (self.xyz[rows] * w_old[:, None] + psum.astype(np.float32)) / w_new[:, None]
        self.w[rows] = np.minimum(w_new, self.cap)
        return rows, inv

    def add_votes(self, handle, cls, weight=1.0):
        """Class half of integrate(), for the points integrate_geometry() returned `handle` for."""
        rows, inv = handle
        voting = cls < self.n_classes
        if not voting.any():
            return
        m = len(rows)
        hist = np.bincount(inv[voting] * self.n_classes + cls[voting].astype(np.int64),
                           minlength=m * self.n_classes).reshape(m, self.n_classes).astype(np.float32) * weight
        v = self.votes[rows] + hist
        tot = v.sum(axis=1, keepdims=True)
        v *= np.minimum(1.0, self.cap / np.maximum(tot, 1e-6))
        self.votes[rows] = v

    def classes(self, rows_img):
        """Majority class of each rendered voxel (render_rows output); NO_CLASS where none / no votes."""
        out = np.full(rows_img.shape, NO_CLASS, dtype=np.uint8)
        hit = rows_img >= 0
        v = self.votes[rows_img[hit]]
        out[hit] = np.where(v.sum(axis=1) > 0, v.argmax(axis=1), NO_CLASS)
        return out

    def crop(self, centre, radius):
        """Drop voxels farther than `radius` (xy) from `centre` -- keeps the online map local."""
        if self.n == 0:
            return
        keep = np.nonzero(np.hypot(self.xyz[:self.n, 0] - centre[0], self.xyz[:self.n, 1] - centre[1]) <= radius)[0]
        if len(keep) == self.n:
            return
        keys = np.array(list(self.index.keys()), dtype=np.int64)
        rows = np.array(list(self.index.values()), dtype=np.int64)
        remap = -np.ones(self.n, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        for name in ("votes", "xyz", "w"):
            arr = getattr(self, name)
            arr[:len(keep)] = arr[keep]
            arr[len(keep):self.n] = 0
        self.index = {k: int(remap[r]) for k, r in zip(keys.tolist(), rows.tolist()) if remap[r] >= 0}
        self.n = len(keep)

    def render(self, pos, q_xyzw, W, H, hfov_deg, max_range=6.0, min_weight=2.0, scale=2, max_radius=4, fill=0):
        """Depth (H,W float32, inf = nothing) + class IDs (H,W uint8, NO_CLASS = nothing / no votes)."""
        depth, rows = self.render_rows(pos, q_xyzw, W, H, hfov_deg, max_range, min_weight, scale, max_radius, fill)
        return depth, self.classes(rows)

    def render_rows(self, pos, q_xyzw, W, H, hfov_deg, max_range=6.0, min_weight=2.0, scale=2, max_radius=4, fill=0):
        """The map seen from a camera, geometry only: depth (H,W float32, inf = nothing) + the voxel row behind
        each pixel (H,W int64, -1 = nothing), so classes can be looked up later (classes()), once the votes of
        the same frame are in. Every voxel's mean point is splatted as a square about one voxel wide, nearest
        wins; rendered at 1/`scale` resolution and blown up (speed); `min_weight` drops voxels seen too few times.
        `max_radius` caps the splat (at render resolution): 4 leaves holes within ~1 m, where a voxel is wider.
        `fill` > 0 (2026-11-18): that many passes closing cracks -- an empty pixel between two hits (left/right or
        up/down) less than 10 % apart in depth takes the nearer one; whole empty areas stay empty."""
        depth = np.full((H, W), np.inf, dtype=np.float32)
        rows_img = np.full((H, W), -1, dtype=np.int64)
        if self.n == 0:
            return depth, rows_img
        sel = np.nonzero(self.w[:self.n] >= min_weight)[0]
        qi = np.array([-q_xyzw[0], -q_xyzw[1], -q_xyzw[2], q_xyzw[3]], dtype=np.float32)
        p = quat_rotate(qi, self.xyz[sel] - np.asarray(pos, dtype=np.float32))
        x = p[:, 0]
        vis = (x > 0.05) & (x < max_range)
        sel, p, x = sel[vis], p[vis], x[vis]
        h, w = (H + scale - 1) // scale, (W + scale - 1) // scale
        fx = W / (2 * np.tan(np.radians(hfov_deg) / 2)) / scale
        u = w / 2.0 - fx * p[:, 1] / x
        v = h / 2.0 - fx * p[:, 2] / x
        r = np.clip(np.ceil(0.5 * self.voxel * fx / x - 0.5), 0, max_radius).astype(np.int64)
        inb = (u > -max_radius) & (u < w + max_radius) & (v > -max_radius) & (v < h + max_radius)
        sel, x, u, v, r = sel[inb], x[inb], u[inb].astype(np.int64), v[inb].astype(np.int64), r[inb]
        # depth in 0.1 mm in the high bits, voxel row in the low 26: one np.minimum.at does the z-buffer
        code = (np.round(x * 1e4).astype(np.int64) << 26) | sel
        buf = np.full(h * w, np.iinfo(np.int64).max, dtype=np.int64)
        for rad in range(max_radius + 1):
            m = r == rad
            if not m.any():
                continue
            for dv in range(-rad, rad + 1):
                for du in range(-rad, rad + 1):
                    uu, vv = u[m] + du, v[m] + dv
                    ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                    np.minimum.at(buf, vv[ok] * w + uu[ok], code[m][ok])
        hit = buf != np.iinfo(np.int64).max
        if fill:
            img = buf.reshape(h, w)
            for _ in range(fill):
                empty = img == np.iinfo(np.int64).max
                if not empty.any():
                    break
                best = img.copy()
                for ax in (0, 1):
                    a_, b_ = np.roll(img, 1, axis=ax), np.roll(img, -1, axis=ax)
                    ok = empty & (a_ != np.iinfo(np.int64).max) & (b_ != np.iinfo(np.int64).max)
                    if ax == 0:
                        ok[[0, -1], :] = False
                    else:
                        ok[:, [0, -1]] = False
                    da, db = (a_ >> 26).astype(np.float64), (b_ >> 26).astype(np.float64)
                    ok &= np.abs(da - db) < 0.1 * np.minimum(da, db)
                    best = np.where(ok, np.minimum(best, np.minimum(a_, b_)), best)
                img = best
            buf = img.reshape(-1)
            hit = buf != np.iinfo(np.int64).max
        small_d = np.where(hit, (buf >> 26) / 1e4, np.inf).astype(np.float32).reshape(h, w)
        small_r = np.where(hit, buf & ((1 << 26) - 1), -1).reshape(h, w)
        depth[:] = np.repeat(np.repeat(small_d, scale, axis=0), scale, axis=1)[:H, :W]
        rows_img[:] = np.repeat(np.repeat(small_r, scale, axis=0), scale, axis=1)[:H, :W]
        return depth, rows_img
