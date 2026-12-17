#!/usr/bin/env python3
"""Offline analysis of the stair map on recordings of record_scene_percep.py (2026-12-04).

Replays each episode's frames through scene_perception_node.stairs_step (the node's own code) and compares
the map with the real flights of the Stair.usdc building (collision_tris.npz, meshes Stair_Flight*):

    A  sem = Mask2Former (/segmentation/filtered), pose = leg odometry   -- what the node had
    B  sem = ground truth (/segmentation/gt),       pose = leg odometry   -- A - B: Mask2Former
    C  sem = Mask2Former,                           pose = sim truth      -- A - C: odometry drift
    D  sem = ground truth,                          pose = sim truth      -- the stair map itself

Per real flight, of the map flight matched to it at the end of the episode: direction error (deg), centreline
offset at the flight's middle (m, + = to the flight's left going up), error of its low / high end along the
flight and of its low / high height (m, + = past the real one); "-" if no map flight matched. phantom = confirmed
map flights (>= CONFIRM_HITS views) matching no real flight. With --events, mode A's state changes with the
robot's true position.

    python3 scene_percep_offline.py ../scene_percep_rec/3f_2026-12-04 [--episodes 12,13] [--events]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "isaac_sim_bridge"))
import stair_map as SM  # noqa: E402
from scene_perception_node import frame_points, stairs_class_id, stairs_step  # noqa: E402

TRIS = os.path.join(_HERE, "..", "stair_usd_scene", "collision_tris.npz")


def real_flights(path=TRIS):
    """Stair_Flight* meshes -> dicts in the stair map's terms (dir uphill, t_centre, s_lo/s_hi, z_low/z_high)."""
    d = np.load(path)
    out = []
    for i, name in enumerate(d["mesh_names"]):
        name = str(name)
        if not name.startswith("Stair_Flight"):
            continue
        v = d["tris"][d["owner"] == i].reshape(-1, 3).astype(np.float64)
        lo, hi = v.min(0), v.max(0)
        c = [np.corrcoef(v[:, a], v[:, 2])[0, 1] for a in (0, 1)]
        a = int(np.argmax(np.abs(c)))
        dvec = np.zeros(2)
        dvec[a] = np.sign(c[a])
        p = np.array([-dvec[1], dvec[0]])
        corners = np.array([[lo[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]], [hi[0], lo[1]]])
        s, t = corners @ dvec, corners @ p
        out.append({"name": name, "dir": dvec, "t_centre": 0.5 * (t.min() + t.max()), "half_width": 0.5 * (t.max() - t.min()),
                    "s_lo": s.min(), "s_hi": s.max(), "z_low": lo[2], "z_high": hi[2]})
    return sorted(out, key=lambda f: f["z_low"])


def compare(map_flights, real):
    """-> per real flight (error dict or None), phantom count."""
    conf = [f for f in map_flights if f["hits"] >= SM.CONFIRM_HITS]
    used, res = set(), []
    for r in real:
        p = np.array([-r["dir"][1], r["dir"][0]])
        best = None
        for f in conf:
            if float(f["dir"] @ r["dir"]) < SM.MATCH_DIR or f["z_high"] < r["z_low"] or f["z_low"] > r["z_high"]:
                continue
            # the map's centreline at the real flight's middle, across the real flight
            s_mid = 0.5 * (r["s_lo"] + r["s_hi"])
            fp = np.array([-f["dir"][1], f["dir"][0]])
            xy = r["dir"] * s_mid + p * r["t_centre"]                   # real middle point
            # point on the map centreline nearest to it
            q = f["dir"] * float(xy @ f["dir"]) + fp * f["t_centre"]
            off = float((q - xy) @ p)
            if best is None or abs(off) < abs(best[1]):
                best = (f, off)
        if best is None:
            res.append(None)
            continue
        f, off = best
        used.add(f["id"])
        ang = np.degrees(np.arccos(np.clip(float(f["dir"] @ r["dir"]), -1, 1)))
        # map ends along the real direction: the map's end points projected on it
        fp = np.array([-f["dir"][1], f["dir"][0]])
        ends = [float((f["dir"] * s + fp * f["t_centre"]) @ r["dir"]) for s in (f["s_lo"], f["s_hi"])]
        res.append({"id": f["id"], "ang": ang, "off": off, "s_lo": r["s_lo"] - min(ends), "s_hi": max(ends) - r["s_hi"],
                    "z_low": r["z_low"] - f["z_low"], "z_high": f["z_high"] - r["z_high"], "hits": f["hits"], "walked": f["walked"]})
    phantom = [f for f in conf if f["id"] not in used]
    return res, phantom


def load_episode(files):
    out = []
    for fn in files:
        d = np.load(fn)
        st = json.loads(str(d["state"]))
        out.append({"sem": d["sem"], "gt": d["gt"], "depth": d["depth"], "po": d["pose_odom"], "pt": d["pose_true"], "st": st,
                    "stairs": str(d["stairs"])})
    return out


def replay(frames, stairs_id, sem_key, true_pose, events=False):
    smap = SM.StairMap()
    ev, last = [], None
    for k, fr in enumerate(frames):
        st = dict(fr["st"])
        pose = fr["pt"] if true_pose else fr["po"]
        if true_pose:   # the robot where the sim had it: shift the odometry state by the camera's pose error
            dxy = fr["pt"][:2] - fr["po"][:2]
            st["xy"] = [st["xy"][0] + dxy[0], st["xy"][1] + dxy[1]]
            st["feet_z"] = st["feet_z"] + fr["pt"][2] - fr["po"][2]
        ids, xyz = frame_points(fr[sem_key], fr["depth"], pose[:3], pose[3:], st["hfov"])
        sub, state = stairs_step(smap, ids, xyz, fr["depth"], st, stairs_id)
        if events and (state, smap.target) != last:
            ev.append((k, state, smap.target, fr["pt"][:3].copy()))
            last = (state, smap.target)
    return smap, ev


def fmt(e):
    if e is None:
        return "        -        "
    return f"{e['ang']:4.1f} {e['off']:+5.2f} {e['s_lo']:+5.2f} {e['s_hi']:+5.2f} {e['z_low']:+5.2f} {e['z_high']:+5.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--episodes", default="", help="comma list (default: every episode with >= 50 frames)")
    ap.add_argument("--events", action="store_true")
    ap.add_argument("--modes", default="ABCD")
    args = ap.parse_args()
    stairs_id = stairs_class_id()
    real = real_flights()
    print("real flights:", "; ".join(f"{r['name']} up=({r['dir'][0]:+.0f},{r['dir'][1]:+.0f}) across={r['t_centre']:.2f} "
                                     f"s={r['s_lo']:.2f}-{r['s_hi']:.2f} z={r['z_low']:.2f}-{r['z_high']:.2f}" for r in real))
    by_ep = defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(args.rec, "ep*.npz"))):
        by_ep[int(os.path.basename(fn)[2:5])].append(fn)
    eps = [int(e) for e in args.episodes.split(",")] if args.episodes else [e for e, f in sorted(by_ep.items()) if len(f) >= 50]
    modes = {"A": ("sem", False), "B": ("gt", False), "C": ("sem", True), "D": ("gt", True)}
    print("per real flight: angle(deg) centreline-offset s_lo s_hi z_low z_high (m)   | phantom = confirmed map flights matching none")
    tot = defaultdict(list)
    for ep in eps:
        frames = load_episode(sorted(by_ep[ep]))
        drift = np.linalg.norm(frames[-1]["pt"][:2] - frames[-1]["po"][:2])
        print(f"--- episode {ep}: {len(frames)} frames, final cam xy drift {drift:.2f} m, top z reached {max(f['pt'][2] for f in frames):.2f}")
        for m in args.modes:
            smap, ev = replay(frames, stairs_id, *modes[m], events=args.events and m == "A")
            res, phantom = compare(smap.flights, real)
            for r, e in zip(real, res):
                tot[(m, r["name"])].append(e)
            tot[(m, "phantom")].append(len(phantom))
            print(f"  {m}: " + " | ".join(fmt(e) for e in res) + f" | phantom {len(phantom)}")
            for k, state, tgt, p in ev:
                print(f"      frame {k:4d} {state:10s} target={tgt}  true=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})")
    print("=== means over episodes (only flights matched) ===")
    for m in args.modes:
        cells = []
        for r in real:
            es = [e for e in tot[(m, r["name"])] if e is not None]
            if not es:
                cells.append(f"{r['name'][-7:]}: none")
                continue
            a = np.array([[e["ang"], e["off"], e["s_lo"], e["s_hi"], e["z_low"], e["z_high"]] for e in es])
            mabs = np.abs(a).mean(0)
            cells.append(f"{r['name'][-7:]} ({len(es)}/{len(tot[(m, r['name'])])}): |ang| {mabs[0]:.1f} |off| {mabs[1]:.2f} "
                         f"s_hi {a[:, 3].mean():+.2f} z_high {a[:, 5].mean():+.2f}")
        print(f"  {m}: " + " ; ".join(cells) + f" ; phantom mean {np.mean(tot[(m, 'phantom')]):.1f}")


if __name__ == "__main__":
    main()
