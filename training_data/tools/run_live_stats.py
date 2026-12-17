"""Live per-episode stats of a run from its Isaac Sim log (user 2026-12-15 "邊跑邊算準確率"): how many episodes
reach the final goal, and the leg odometry's error against the sim's truth. Reads the log as it grows
(viplanner_control's "[viplanner] episode N: ..." lines and its "DIAG leg-odometry pose" line every 100 steps),
so it needs nothing from the run but its log. Prints a summary at every episode end and writes it to --out
(overwritten with the running total). The segmentation's accuracy is seg_live_accuracy.py's.

    python3 run_live_stats.py ~/isaac-sim-docker/<launch log> [--out file]   (counts the log from its start)

Per episode: outcome (REACHED / FELL / stopped at max_steps / out), steps, waypoints reached, the true distance to
the goal at the end (REACHED lines), leg odometry xy / z error: mean, max and at the end (truth vs estimate).
"""
import argparse
import os
import re
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
RE_START = re.compile(r"\[viplanner\] episode (\d+): starting control loop")
RE_WP = re.compile(r"\[viplanner\] episode (\d+): reached waypoint (\d+)/(\d+) at step (\d+)")
RE_REACHED = re.compile(r"\[viplanner\] episode (\d+): REACHED FINAL GOAL at step (\d+), dist=([\d.]+)"
                        r"(?: \(estimate; true dist=([\d.]+)\))?")
RE_FELL = re.compile(r"\[viplanner\] episode (\d+): FELL OVER at step (\d+)")
RE_STOP = re.compile(r"\[viplanner\] episode (\d+): stopped after max_steps=(\d+)")
RE_STUCK = re.compile(r"\[viplanner\] episode (\d+): STUCK at step (\d+)")   # STUCK_STEPS=N
RE_END_OTHER = re.compile(r"\[viplanner\] episode (\d+): (?!starting|reached|REACHED|FELL|stopped|STUCK)(.*)")
RE_LO = re.compile(r"DIAG leg-odometry pose.*xy drift=([\d.]+)m z drift=([+-][\d.]+)m \(step=(\d+)\)")


class Stats:
    def __init__(self):
        self.eps = {}        # episode -> dict
        self.cur = None

    def ep(self, n):
        return self.eps.setdefault(n, dict(outcome=None, steps=None, wps=0, n_wp=None, true_dist=None, xy=[], z=[]))

    def feed(self, line):
        """True when an episode ended on this line."""
        m = RE_START.search(line)
        if m:
            self.cur = int(m.group(1))
            self.ep(self.cur)
            return False
        m = RE_LO.search(line)
        if m and self.cur is not None:
            e = self.ep(self.cur)
            e["xy"].append(float(m.group(1)))
            e["z"].append(float(m.group(2)))
            return False
        m = RE_WP.search(line)
        if m:
            e = self.ep(int(m.group(1)))
            e["wps"], e["n_wp"] = int(m.group(2)), int(m.group(3))
            return False
        for rx, outcome in ((RE_REACHED, "REACHED"), (RE_FELL, "FELL"), (RE_STOP, "stopped"), (RE_STUCK, "STUCK")):
            m = rx.search(line)
            if m:
                e = self.ep(int(m.group(1)))
                e["outcome"], e["steps"] = outcome, int(m.group(2))
                if outcome == "REACHED":
                    e["wps"] = e["n_wp"] or e["wps"] + 1
                    e["true_dist"] = float(m.group(4) or m.group(3))
                return True
        m = RE_END_OTHER.search(line)
        if m and self.ep(int(m.group(1)))["outcome"] is None and "step" in m.group(2):
            self.ep(int(m.group(1)))["outcome"] = "other: " + m.group(2)[:60]
            return True
        return False

    def report(self, log):
        done = [(n, e) for n, e in sorted(self.eps.items()) if e["outcome"]]
        ok = [e for _, e in done if e["outcome"] == "REACHED"]
        lines = [f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {os.path.basename(log)}",
                 f"  finished episodes {len(done)}: reached {len(ok)} ({100 * len(ok) / max(len(done), 1):.0f}%), "
                 + ", ".join(f"{k} {sum(1 for _, e in done if e['outcome'].startswith(k))}"
                             for k in ("FELL", "STUCK", "stopped", "other"))]
        if ok:
            st = np.array([e["steps"] for e in ok])
            td = np.array([e["true_dist"] for e in ok if e["true_dist"] is not None])
            lines.append(f"  reached: steps mean {st.mean():.0f} median {np.median(st):.0f} (min {st.min()}, max {st.max()})"
                         + (f"; true distance to the goal at the end mean {td.mean():.2f} m (max {td.max():.2f})" if len(td) else ""))
        xy_all = [v for _, e in done for v in e["xy"]]
        if xy_all:
            xy_end = np.array([e["xy"][-1] for _, e in done if e["xy"]])
            xy_max = np.array([max(e["xy"]) for _, e in done if e["xy"]])
            z_max = np.array([max(abs(v) for v in e["z"]) for _, e in done if e["z"]])
            lines.append(f"  leg odometry vs truth (every 100 steps): xy mean {np.mean(xy_all):.2f} m, per-episode max "
                         f"mean {xy_max.mean():.2f} / worst {xy_max.max():.2f} m, at the end mean {xy_end.mean():.2f} m; "
                         f"|z| per-episode max mean {z_max.mean():.2f} / worst {z_max.max():.2f} m")
        lines.append("  ep  outcome   steps  waypoints  true dist  xy mean / max / end   |z| max")
        for n, e in done:
            xy = e["xy"] or [float("nan")]
            zz = [abs(v) for v in e["z"]] or [float("nan")]
            td = "" if e["true_dist"] is None else f"{e['true_dist']:.2f} m"
            lines.append(f"  {n:3d} {e['outcome'][:9]:9s} {e['steps'] or 0:6d}   {e['wps']}/{e['n_wp'] or '?'}"
                         f"       {td:8s}   {np.mean(xy):.2f} / {max(xy):.2f} / {xy[-1]:.2f}      {max(zz):.2f}")
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--out", default=os.path.join(_HERE, "..", f"run_stats_{time.strftime('%Y-%m-%d')}.txt"))
    args = ap.parse_args()
    st = Stats()
    with open(args.log, errors="replace") as f:
        while True:
            line = f.readline()
            if not line:
                time.sleep(1.0)
                continue
            if st.feed(line):
                text = st.report(args.log)
                print(text, flush=True)
                with open(args.out, "w") as o:
                    o.write(text + "\n")


if __name__ == "__main__":
    main()
