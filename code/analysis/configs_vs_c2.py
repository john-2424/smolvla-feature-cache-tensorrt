"""v3 · Part 1 · Configs 4 / 6 / 4m against config 2 (and each other): per seed, pooled, run level.

Per seed: paired episode comparison of the two 500-episode finals (paired.py: exact McNemar, Tango 95% interval).
Pooled: the three seeds' 2x2 tables are SUMMED (episode keys repeat across seeds, so files cannot be merged), then
Tango/McNemar on the summed table (n = 1,500). This interval counts episode noise only.
Run level: the three per-seed differences d_i; mean +- t(0.975, 2) * sd / sqrt(3) (t = 4.303). This interval also
counts training-run variance (each seed is a separately trained model), so it is the honest one for "config X trains
a better/worse policy"; with 3 seeds it is wide.
Curves: success on the 100-episode intermediates (states 0-9) per checkpoint; config 6 checkpoints are in
micro-steps (2 per update), so its step S is shown at update S/2.
Usage: python -I configs_vs_c2.py [--root ~/msd_v3/results/part1] [--json out.json] [--arms 4 6 4m 3 5]
2026-12-01 (LIBERO-Spatial): --prefix sp_ reads runs named <prefix>c<cfg>_<seed> (e.g. sp_c3_r1_s1000) and --pairs A:B ...
replaces the built-in pair list (configs shown = those in the pairs). Defaults unchanged (prefix "", built-in pairs).
  e.g. python -I configs_vs_c2.py --root ~/msd_v3/results/part1_spatial --prefix sp_ --pairs 3:1   (+ 2:1 3:2 with c2)
"""
import argparse, json, math, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired import compare, episodes, mcnemar_exact, tango_ci  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = ["r1_s1000", "r2_s1001", "r3_s1002"]
FINAL = {"1": "020000", "2": "020000", "3": "020000", "4": "020000", "4m": "020000", "5": "020000", "6": "040000", "7": "240000"}
MICRO = {"6": 2}
T975_2 = 4.302652729911275


def final_path(root, cfg, seed, prefix=""):
    return os.path.join(root, f"{prefix}c{cfg}_{seed}", f"step{FINAL[cfg]}_n50", "eval_info.json")


def curve(root, cfg, seed, prefix=""):
    d = os.path.join(root, f"{prefix}c{cfg}_{seed}")
    out = {}
    if not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        if name.endswith("_n10") and os.path.isfile(os.path.join(d, name, "eval_info.json")):
            s = int(name[4:10]) // MICRO.get(cfg, 1)
            out[s] = json.load(open(os.path.join(d, name, "eval_info.json")))["overall"]["n_success"]
    return out


def pair(root, A, B, prefix=""):
    per, missing = [], []
    for s in SEEDS:
        pa, pb = final_path(root, A, s, prefix), final_path(root, B, s, prefix)
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            missing.append(s)
            continue
        per.append({"seed": s, **compare(episodes(pa), episodes(pb), 0.03)})
    res = {"A": f"{prefix}c{A}", "B": f"{prefix}c{B}", "per_seed": per, "missing_seeds": missing}
    if per:
        b = sum(r["b_A_only"] for r in per); c = sum(r["c_B_only"] for r in per); n = sum(r["n"] for r in per)
        lo, hi = tango_ci(b, c, n)
        res["pooled"] = {"n": n, "b_A_only": b, "c_B_only": c, "diff": (b - c) / n, "tango95": [lo, hi],
                         "mcnemar_exact_p": mcnemar_exact(b, c),
                         "succ_A": sum(r["succ_A"] * r["n"] for r in per) / n,
                         "succ_B": sum(r["succ_B"] * r["n"] for r in per) / n}
    if len(per) == 3:
        d = [r["diff_A_minus_B"] for r in per]
        m, sd = statistics.mean(d), statistics.stdev(d)
        res["run_level"] = {"diffs": d, "mean": m, "sd": sd, "t95": [m - T975_2 * sd / math.sqrt(3),
                                                                     m + T975_2 * sd / math.sqrt(3)]}
    return res


def pts(x):
    return f"{100 * x:+.1f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/msd_v3/results/part1"))
    ap.add_argument("--arms", nargs="+", default=["4", "6", "4m"])
    ap.add_argument("--json")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--pairs", nargs="+", help="A:B config pairs (A - B); replaces the built-in list")
    a = ap.parse_args()
    PFX = a.prefix
    if a.pairs:
        pairs = [tuple(x.split(":")) for x in a.pairs]
        assert all(len(t) == 2 and all(c in FINAL for c in t) for t in pairs), f"bad --pairs {a.pairs}"
        cfgs = list(dict.fromkeys(c for t in pairs for c in t))
    else:
        cfgs = ["1", "2"] + a.arms
    out = {"finals": {}, "curves": {}, "comparisons": []}
    for c in cfgs:
        for s in SEEDS:
            p = final_path(a.root, c, s, PFX)
            if os.path.isfile(p):
                out["finals"][f"{PFX}c{c}_{s}"] = json.load(open(p))["overall"]["n_success"]
            out["curves"][f"{PFX}c{c}_{s}"] = curve(a.root, c, s, PFX)
    if not a.pairs:
        pairs = [(x, "2") for x in a.arms] + [("6", "4")] + ([("4m", "4")] if "4m" in a.arms else []) + ([("5", "4m"), ("5", "4")] if "5" in a.arms else [])
    for A, B in pairs:
        out["comparisons"].append(pair(a.root, A, B, PFX))
    print("Finals (successes / 500):")
    for c in cfgs:
        print(f"  {PFX}c{c}: " + "  ".join(str(out["finals"].get(f"{PFX}c{c}_{s}", "-")) for s in SEEDS))
    print("Comparisons (A - B, points):")
    for r in out["comparisons"]:
        line = f"  {r['A']} vs {r['B']}: "
        line += "  ".join(f"{x['seed']} {pts(x['diff_A_minus_B'])} [{pts(x['tango95'][0])}, {pts(x['tango95'][1])}]"
                          f" p={x['mcnemar_exact_p']:.3f}" for x in r["per_seed"])
        if "pooled" in r:
            P = r["pooled"]
            line += f"\n      pooled {pts(P['diff'])} [{pts(P['tango95'][0])}, {pts(P['tango95'][1])}] p={P['mcnemar_exact_p']:.3g}"
        if "run_level" in r:
            R = r["run_level"]
            line += f"   run-level {pts(R['mean'])} [{pts(R['t95'][0])}, {pts(R['t95'][1])}]"
        if r["missing_seeds"]:
            line += f"   (missing: {', '.join(r['missing_seeds'])})"
        print(line)
    print("Curves (successes / 100 at update step):")
    for k, v in out["curves"].items():
        if v:
            print(f"  {k}: " + " ".join(f"{s // 1000 if s % 1000 == 0 else s / 1000}k:{n}" for s, n in sorted(v.items())))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
