"""v3 · Paired latency (ABAB x rounds) and energy per chunk on the Orin NX.

ELI5: the Jetson's speed drifts a little with temperature and clocks, so we never time engine A once and engine B
later. Each round times every engine in order and then in reverse order (A B C ... C B A), and we repeat rounds.
A difference only counts if every round agrees in sign and the gap is more than twice the round-to-round wobble.

Latency: one process, same bundle input for all engines, warm-up chunks then CUDA-event timing of vision / prefix /
10 x expert_step / whole chunk (trt_runtime.SmolVLARuntime). Per engine per round: median and p95 of all its blocks.
Valid only if the reference engine's (default fp16st) per-round medians have CV < 2%.
Like-typed baselines (--pairs, added 2026-11-30 after review): "int8n:fp16n,int8q32:fp32,..." adds a "paired" block that
compares each engine with ITS OWN baseline (weakly typed int8n / int8n0 / int8best vs naive fp16n, so a speed-up from
TRT dropping the FP32 islands is not credited to INT8; int8q32 vs strict fp32; int8q / best vs fp16st). Every label
not named in --pairs is paired with --ref. A pair is valid only if BOTH engines' per-round chunk medians have CV < 2%.
Energy (--energy LABELS): per engine per round: 30 s idle, then a 60 s chunk loop, power_logger.py (INA3221, 20 Hz)
as a subprocess. "Sustained-loop busy J/chunk" = integral of VDD_IN over the loop / chunks, at 100% duty with
tegrastats running (the same for every engine). It is NOT the cost card's 3.04 J (analysis/arm_energy.py integrates only
closed-loop request intervals at low duty; the 2026-11-30 probe measured the same fp16st engine at 3.40 J here). Report
INT8 energy only as paired ratios / deltas against the in-session fp16st loop.
J/chunk above idle = (mean busy P - that round's idle median P) x loop time / chunks; VDD_CPU_GPU_CV likewise.
power_logger and tegrastats are always terminated in a finally clause (also on an exception).
Optional second source: --trtexec runs `trtexec --loadEngine --noDataTransfers --warmUp=2000 --duration=20` per stage.
tegrastats (clocks, temperatures) is logged beside the run when available (no sudo).

Engines: --engines "fp16st=DIR;int8q=DIR;mix=vision=DIR,prefix=DIR,expert_step=DIR" (a label maps to one folder
with the three plans, or to per-stage folders).
Usage: python bench_pair.py --engines "..." --bundle .../bundle_129399.pt --out bench.json [--rounds 3] [--energy fp16st,int8q]
       [--pairs int8n:fp16n,int8q32:fp32]
"""
import argparse, csv, glob, json, os, re, statistics, subprocess, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trt_runtime import Engine, SmolVLARuntime  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--engines", required=True)
ap.add_argument("--ref", default="fp16st")
ap.add_argument("--pairs", default="", help="engine:baseline,... like-typed baselines; other engines pair with --ref")
ap.add_argument("--bundle", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--iters", type=int, default=30, help="timed chunks per block (each engine gets 2 blocks per round)")
ap.add_argument("--energy", default="", help="comma list of labels for the 30 s idle / 60 s busy energy loops")
ap.add_argument("--idle_s", type=float, default=30.0)
ap.add_argument("--busy_s", type=float, default=60.0)
ap.add_argument("--trtexec", action="store_true")
ap.add_argument("--inputs", default="host", choices=["host", "gpu"], help="where the bundle inputs live (host = deployment)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
R = os.path.expanduser("~/msd_v3")
T0 = time.time()


def log(*x):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s]", *x, flush=True)


spec = {}
for item in a.engines.split(";"):
    lab, rest = item.split("=", 1)
    spec[lab] = dict(kv.split("=", 1) for kv in rest.split(",")) if "," in rest else {s: rest for s in ("vision", "prefix", "expert_step")}
assert a.ref in spec, f"reference {a.ref} not in --engines"
cache = {}


def engine(path):
    if path not in cache:
        cache[path] = Engine(path)
    return cache[path]


RT = {lab: SmolVLARuntime(*(engine(os.path.join(d[s], f"{s}.plan")) for s in ("vision", "prefix", "expert_step"))) for lab, d in spec.items()}
B = torch.load(a.bundle, map_location="cpu", weights_only=True)["inputs"]
# Inputs live on the HOST, as in the deployed policy server (numpy from ZMQ) and in parity_harness.py's latency loop.
# Found 2026-11-30: with GPU-resident inputs fp16st's vision stage times ~18 ms SLOWER (101 vs 83 ms; int8q +2 ms), so
# the input placement changes the comparison; host inputs reproduce the closed-loop and trtexec numbers (83 / 81.7 ms).
IN = [B["pixels"], B["lt48"], B["lm48"], B["state"], B["noise"]]
if a.inputs == "gpu":
    IN = [x.cuda() for x in IN]
PAIRS = {}
for kv in (x for x in a.pairs.split(",") if x):
    e, b = kv.split(":", 1)
    assert e in spec and b in spec, f"--pairs {kv}: both labels must be in --engines"
    PAIRS[e] = b
mode = os.popen("nvpmodel -q 2>/dev/null | head -1").read().strip()
teg = None
CHILDREN = []  # every subprocess this script starts; all are ended in the finally clause below


def stop(p):
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()


try:
    teg_log = a.out.replace(".json", ".tegrastats.log")
    teg = subprocess.Popen(["tegrastats", "--interval", "1000", "--logfile", teg_log], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    CHILDREN.append(teg)
except Exception as e:
    log("tegrastats not started:", e)
try:
    main_ok = False


    def block(lab, n):
        T = []
        for _ in range(n):
            t = {}
            RT[lab].chunk(*IN, timing=t)
            T.append(t)
        return T


    for lab in spec:  # warm-up every engine once before any timing
        block(lab, a.warmup)
    order = list(spec)
    lat = {lab: [] for lab in spec}  # per round: list of timing dicts
    for r in range(a.rounds):
        seq = order + order[::-1]
        per = {lab: [] for lab in spec}
        for lab in seq:
            per[lab] += block(lab, a.iters)
        for lab in spec:
            lat[lab].append(per[lab])
        log(f"round {r + 1}: " + ", ".join(f"{lab} {statistics.median(x['chunk_ms'] for x in per[lab]):.2f}" for lab in spec))


    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


    res = {"power_mode": mode, "bundle": a.bundle, "rounds": a.rounds, "iters_per_block": a.iters, "warmup": a.warmup, "engines": spec, "latency": {}}
    for lab in spec:
        rounds = []
        for T in lat[lab]:
            rounds.append({k: {"median": statistics.median(x[k] for x in T), "p95": q([x[k] for x in T], 0.95)} for k in T[0]})
        allT = [x for T in lat[lab] for x in T]
        res["latency"][lab] = {"per_round": rounds, "overall": {k: {"median": statistics.median(x[k] for x in allT), "p95": q([x[k] for x in allT], 0.95)} for k in allT[0]}}
    ref_r = [rd["chunk_ms"]["median"] for rd in res["latency"][a.ref]["per_round"]]
    cv = statistics.pstdev(ref_r) / statistics.mean(ref_r)
    res["ref_cv"] = cv
    res["valid"] = cv < 0.02
    spread = max(ref_r) - min(ref_r)
    res["paired_vs_ref"] = {}
    for lab in spec:
        if lab == a.ref:
            continue
        out = {}
        for k in ("vision_ms", "prefix_ms", "expert10_ms", "chunk_ms"):
            d = [x[k]["median"] - y[k]["median"] for x, y in zip(res["latency"][lab]["per_round"], res["latency"][a.ref]["per_round"])]
            ratio = [x[k]["median"] / y[k]["median"] for x, y in zip(res["latency"][lab]["per_round"], res["latency"][a.ref]["per_round"])]
            rs = [y[k]["median"] for y in res["latency"][a.ref]["per_round"]]
            sp = max(rs) - min(rs)
            same_sign = all(x > 0 for x in d) or all(x < 0 for x in d)
            out[k] = {"delta_ms_per_round": d, "ratio_per_round": ratio, "ref_round_spread_ms": sp,
                      "counts": bool(res["valid"] and same_sign and min(abs(x) for x in d) > 2 * sp)}
        res["paired_vs_ref"][lab] = out

    def round_cv(lab):
        rr = [rd["chunk_ms"]["median"] for rd in res["latency"][lab]["per_round"]]
        return statistics.pstdev(rr) / statistics.mean(rr)

    res["round_cv"] = {lab: round_cv(lab) for lab in spec}
    res["paired"] = {}  # every engine vs its like-typed baseline (--pairs), else vs --ref
    for lab in spec:
        base = PAIRS.get(lab, a.ref)
        if lab == base:
            continue
        ok = res["round_cv"][lab] < 0.02 and res["round_cv"][base] < 0.02
        out = {"engine": lab, "baseline": base, "baseline_source": "--pairs" if lab in PAIRS else "--ref", "valid": ok}
        for k in ("vision_ms", "prefix_ms", "expert10_ms", "chunk_ms"):
            E = res["latency"][lab]["per_round"]; Bs = res["latency"][base]["per_round"]
            d = [x[k]["median"] - y[k]["median"] for x, y in zip(E, Bs)]
            rs = [y[k]["median"] for y in Bs]
            sp = max(rs) - min(rs)
            same_sign = all(x > 0 for x in d) or all(x < 0 for x in d)
            out[k] = {"delta_ms_per_round": d, "ratio_per_round": [x[k]["median"] / y[k]["median"] for x, y in zip(E, Bs)],
                      "base_round_spread_ms": sp, "counts": bool(ok and same_sign and min(abs(x) for x in d) > 2 * sp)}
        res["paired"][f"{lab}_vs_{base}"] = out
    log("latency", json.dumps({lab: round(v["overall"]["chunk_ms"]["median"], 2) for lab, v in res["latency"].items()}), f"ref CV {cv:.4f}")

    # ---- energy: 30 s idle then 60 s busy per engine per round, power_logger as a subprocess
    if a.energy:
        res["energy"] = {}
        edir = os.path.splitext(a.out)[0] + "_power"
        os.makedirs(edir, exist_ok=True)
        labs = [x for x in a.energy.split(",") if x]
        for r in range(a.rounds):
            for lab in (labs if r % 2 == 0 else labs[::-1]):
                f = os.path.join(edir, f"power_{lab}_r{r + 1}.csv")
                if os.path.exists(f):
                    os.remove(f)  # our own file from an aborted earlier attempt of this same run
                pl = subprocess.Popen([sys.executable, os.path.join(R, "code/nx/power_logger.py"), "--out", f, "--hz", "20"])
                CHILDREN.append(pl)
                time.sleep(2.0)
                t_idle0 = time.time(); time.sleep(a.idle_s); t_idle1 = time.time()
                torch.cuda.synchronize()
                t_b0 = time.time(); n = 0
                while time.time() - t_b0 < a.busy_s:
                    RT[lab].chunk(*IN); n += 1
                torch.cuda.synchronize(); t_b1 = time.time()
                time.sleep(1.0)
                stop(pl)
                rows = [x for x in csv.reader(l for l in open(f) if not l.startswith("#"))]
                hdr, rows = rows[0], [[float(v) for v in x] for x in rows[1:] if len(x) == len(rows[0])]
                iin = hdr.index(next(h for h in hdr if h.startswith("VDD_IN")))
                icg = hdr.index(next(h for h in hdr if "CPU_GPU" in h))
                idle = [x for x in rows if t_idle0 <= x[0] <= t_idle1]
                busy = [x for x in rows if t_b0 <= x[0] <= t_b1]

                def integ(rr, i):
                    return sum((rr[k + 1][0] - rr[k][0]) * (rr[k][i] + rr[k + 1][i]) / 2000.0 for k in range(len(rr) - 1))  # mW*s/1000 = J
                T = busy[-1][0] - busy[0][0]
                e = {"chunks": n, "busy_s": T, "idle_median_W_in": statistics.median(x[iin] for x in idle) / 1000,
                     "busy_mean_W_in": statistics.mean(x[iin] for x in busy) / 1000,
                     "J_per_chunk_busy_in": integ(busy, iin) / n, "J_per_chunk_busy_cpu_gpu_cv": integ(busy, icg) / n,
                     "idle_median_W_cpu_gpu_cv": statistics.median(x[icg] for x in idle) / 1000}
                e["J_per_chunk_above_idle_in"] = (integ(busy, iin) - e["idle_median_W_in"] * T) / n
                e["J_per_chunk_above_idle_cpu_gpu_cv"] = (integ(busy, icg) - e["idle_median_W_cpu_gpu_cv"] * T) / n
                res["energy"].setdefault(lab, []).append(e)
                log("energy", lab, f"r{r + 1}", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}))
        res["energy_summary"] = {lab: {k: statistics.median(e[k] for e in v) for k in v[0]} for lab, v in res["energy"].items()}

    # ---- optional second source: trtexec timing of each stage plan
    if a.trtexec:
        res["trtexec"] = {}
        for lab, d in spec.items():
            for s in ("vision", "prefix", "expert_step"):
                p = os.path.join(d[s], f"{s}.plan")
                if p in [x.get("plan") for x in res["trtexec"].values()]:
                    continue
                out = subprocess.run(["/usr/src/tensorrt/bin/trtexec", f"--loadEngine={p}", "--noDataTransfers", "--warmUp=2000", "--duration=20"],
                                     capture_output=True, text=True).stdout
                m = re.search(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms", out)
                res["trtexec"][f"{lab}/{s}"] = {"plan": p, "median_ms": float(m.group(4)) if m else None, "mean_ms": float(m.group(3)) if m else None}
                log("trtexec", lab, s, res["trtexec"][f"{lab}/{s}"]["median_ms"])
    main_ok = True
finally:
    for p in CHILDREN:
        stop(p)
    if not main_ok:
        log("FAILED: power_logger / tegrastats children stopped")
json.dump(res, open(a.out, "w"), indent=1)
log("done", a.out, "valid" if res["valid"] else "INVALID (ref CV >= 2%)")
