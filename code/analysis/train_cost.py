"""v3 · Part 1 training cost per run on the 5080 (GPU 1): wall time, steady step rate, GPU energy.

Inputs per run in ~/msd_v3/logs/<run>/: meta.txt (start=/end= ISO times), power.csv (nvidia-smi 10 Hz:
"YYYY/MM/DD HH:MM:SS.fff, power_W, util_%, mem_MiB"), train.log (tqdm "N/20000 [elapsed<...,  X step/s]").
GPU energy = trapezoid of power over the run; idle-subtracted energy uses the median of the first 2 s
(GPU 1 idle before the job initialises CUDA). Usage: python3 -I train_cost.py run1 run2 ...
"""
import json, os, re, sys
from datetime import datetime

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
L = os.path.expanduser("~/msd_v3/logs")
rows = []
for run in sys.argv[1:]:
    meta = open(f"{L}/{run}/meta.txt").read()
    st = datetime.fromisoformat(re.search(r"start=(\S+)", meta).group(1))
    en = re.search(r"end=(\S+)", meta)
    en = datetime.fromisoformat(en.group(1)) if en else None
    t, p = [], []
    for line in open(f"{L}/{run}/power.csv"):
        f = [x.strip() for x in line.split(",")]
        try:
            t.append(datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()); p.append(float(f[1]))
        except (ValueError, IndexError):
            pass
    t, p = np.array(t), np.array(p)
    trap = getattr(np, "trapezoid", None) or np.trapz
    E = float(trap(p, t)); idle = float(np.median(p[t <= t[0] + 2.0]))
    log = open(f"{L}/{run}/train.log", errors="replace").read()
    rates = [float(x) for x in re.findall(r"([0-9.]+)step/s\]", log)]
    steady = float(np.median(rates[len(rates) // 4:])) if rates else float("nan")
    loop = re.findall(r"20000/20000 \[([0-9:]+)<", log)
    rows.append({"run": run, "wall_min": ((en.timestamp() if en else t[-1]) - st.timestamp()) / 60,
                 "loop_elapsed": loop[-1] if loop else None, "steady_step_s": steady,
                 "gpu_energy_kJ": E / 1000, "gpu_idle_W": idle, "gpu_dyn_kJ": (E - idle * (t[-1] - t[0])) / 1000,
                 "gpu_mean_W": E / (t[-1] - t[0])})
for r in rows:
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
