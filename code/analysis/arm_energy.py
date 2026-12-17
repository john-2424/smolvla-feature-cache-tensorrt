"""v3 · Latency and energy of one closed-loop arm block on the Orin NX.

Inputs (both on the NX clock): the INA3221 power CSV (power_logger.py, 20 Hz) and the server request log
(policy_server.py: t_recv, t_send per chunk). The block window is [first t_recv, last t_send] of the requests
selected by --t0/--t1 (a block's requests; use them when one log holds more than one block).

Reported (VDD_IN = whole-module input rail; VDD_CPU_GPU_CV = CPU+GPU+CV rail):
  idle_W        median power while the server is loaded but idle (--idle0/--idle1, default: the 300 s
                before the first request, or the time before it if shorter)
  block_J       energy over the block window (trapezoid over samples)
  busy_J        energy inside the request intervals [t_recv, t_send] only (NX computing a chunk)
  dyn_J         busy_J minus idle_W x busy time  = energy the chunk computation adds above idle
  per chunk / per episode versions, duty cycle (busy time / window), latency percentiles.
Usage: python -I arm_energy.py <power.csv> <requests.jsonl> --episodes N [--t0 T --t1 T --idle0 T --idle1 T] [--json out]
"""
import argparse, json, sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("power"); ap.add_argument("requests")
ap.add_argument("--episodes", type=int, required=True)
ap.add_argument("--t0", type=float, default=-np.inf); ap.add_argument("--t1", type=float, default=np.inf)
ap.add_argument("--idle0", type=float); ap.add_argument("--idle1", type=float)
ap.add_argument("--json")
a = ap.parse_args()

with open(a.power) as f:  # line 1: "# hwmon=... power_mode=...", line 2: column names
    meta = f.readline().strip(); cols = f.readline().strip().split(",")
P = np.loadtxt(a.power, delimiter=",", skiprows=2, ndmin=2)
c = {n: i for i, n in enumerate(cols)}
t = P[:, c["t"]]; rails = {"VDD_IN": P[:, c["VDD_IN_mW"]] / 1000.0, "VDD_CPU_GPU_CV": P[:, c["VDD_CPU_GPU_CV_mW"]] / 1000.0}
R = [json.loads(l) for l in open(a.requests)]
R = [r for r in R if a.t0 <= r["t_recv"] <= a.t1]
assert R, "no requests in the window"
tr = np.array([r["t_recv"] for r in R]); ts = np.array([r["t_send"] for r in R])
w0, w1 = tr.min(), ts.max()
i0 = a.idle0 if a.idle0 is not None else max(t.min(), w0 - 300.0)
i1 = a.idle1 if a.idle1 is not None else w0 - 1.0


def energy(x, y, lo, hi):
    m = (x >= lo) & (x <= hi)
    trap = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 / numpy 1
    return float(trap(y[m], x[m])) if m.sum() > 1 else 0.0


# Busy mask: sample inside any request interval (requests are serial on one REP socket).
order = np.argsort(tr); trs, tss = tr[order], ts[order]
k = np.searchsorted(trs, t, side="right") - 1
busy = (k >= 0) & (t <= tss[np.clip(k, 0, None)])
dt = np.diff(t, append=t[-1]); win = (t >= w0) & (t <= w1)
busy_s = float((ts - tr).sum())
out = {"power_meta": meta, "n_requests": len(R), "episodes": a.episodes, "window_s": w1 - w0, "busy_s": busy_s,
       "duty": busy_s / (w1 - w0), "idle_window": [i0, i1],
       "latency_ms": {k2: {p: float(np.percentile([r[k2] for r in R], p)) for p in (50, 95, 99)}
                      for k2 in ("server_ms", "chunk_ms", "vision_ms", "prefix_ms", "expert10_ms") if k2 in R[0]}}
for name, y in rails.items():
    im = (t >= i0) & (t <= i1)
    idle = float(np.median(y[im])) if im.sum() > 10 else float("nan")
    block = energy(t, y, w0, w1)
    busyJ = float((y * dt)[win & busy].sum())
    dyn = busyJ - idle * float(dt[win & busy].sum())
    out[name] = {"idle_W": idle, "mean_W_block": block / (w1 - w0), "mean_W_busy": busyJ / max(dt[win & busy].sum(), 1e-9),
                 "block_J": block, "busy_J": busyJ, "dyn_J": dyn,
                 "block_J_per_episode": block / a.episodes, "busy_J_per_chunk": busyJ / len(R),
                 "dyn_J_per_chunk": dyn / len(R), "dyn_J_per_episode": dyn / a.episodes}
print(json.dumps(out, indent=1))
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
