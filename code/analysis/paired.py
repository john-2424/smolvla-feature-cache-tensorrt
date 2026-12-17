"""v3 · Paired closed-loop comparison of two arms.

Episodes are paired by (task_id, episode_ix); the seeds stored per episode must agree (checked).
Counts: a = both succeed, b = A succeeds and B fails, c = A fails and B succeeds, d = both fail.
  Difference  Δ = p_A − p_B = (b − c)/n
  Discordance d = (b + c)/n
  Exact McNemar test: two-sided binomial test of b vs Binomial(b + c, 1/2) (McNemar 1947).
  95% interval for Δ: Tango's score interval for paired proportions (Tango 1998, Stat Med 17:891-908):
    Z(δ) = (b − c − nδ) / sqrt(n (2 q(δ) + δ(1 − δ))),
    q(δ) = (sqrt(W² + 8 n c δ(1 − δ)) − W) / (4n),  W = −b − c + (2n − b + c) δ
    CI = {δ : |Z(δ)| ≤ z_{0.975}}, found by bisection (Z is decreasing in δ).
  Non-inferiority at margin −M: lower bound > −M.
Usage: python -I paired.py <eval_info_A.json>[,<more suites>...] <eval_info_B.json>[,...] [--labels A B] [--margin 0.03] [--json out]
Several eval_info files per arm (comma separated, same order) are pooled.
"""
import argparse, json, math, sys

sys.stdout.reconfigure(encoding="utf-8")
Z975 = 1.959963984540054


def episodes(path):
    d = json.load(open(path))
    out = {}
    for t in d["per_task"]:
        for e in t["metrics"]["per_episode"]:
            out[(t["task_group"], t["task_id"], e["episode_ix"])] = (bool(e["success"]), e.get("seed"))
    return out


def tango_z(delta, b, c, n):
    W = -b - c + (2 * n - b + c) * delta
    q = (math.sqrt(max(W * W + 8 * n * c * delta * (1 - delta), 0.0)) - W) / (4 * n)
    var = n * (2 * q + delta * (1 - delta))
    return (b - c - n * delta) / math.sqrt(var) if var > 0 else math.copysign(math.inf, b - c - n * delta)


def tango_ci(b, c, n, z=Z975):
    def root(target, lo, hi):  # Z(lo) > target > Z(hi)
        for _ in range(200):
            mid = (lo + hi) / 2
            if tango_z(mid, b, c, n) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    est = (b - c) / n
    eps = 1e-12
    lo = -1 + eps if tango_z(-1 + eps, b, c, n) <= z else root(z, -1 + eps, est)
    hi = 1 - eps if tango_z(1 - eps, b, c, n) >= -z else root(-z, est, 1 - eps)
    return lo, hi


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(m, i) for i in range(0, k + 1)) / 2 ** m
    return min(1.0, 2 * p)


def compare(A, B, margin):
    keys = sorted(A)
    assert set(keys) == set(B), "the two arms do not cover the same episodes"
    bad = [k for k in keys if A[k][1] != B[k][1]]
    assert not bad, f"seed mismatch on {len(bad)} episodes, e.g. {bad[:3]}"
    a = b = c = d = 0
    for k in keys:
        x, y = A[k][0], B[k][0]
        a += x and y; b += x and not y; c += (not x) and y; d += (not x) and (not y)
    n = len(keys)
    lo, hi = tango_ci(b, c, n)
    return {"n": n, "a_both": a, "b_A_only": b, "c_B_only": c, "d_neither": d,
            "succ_A": (a + b) / n, "succ_B": (a + c) / n, "diff_A_minus_B": (b - c) / n,
            "discordance": (b + c) / n, "tango95": [lo, hi], "mcnemar_exact_p": mcnemar_exact(b, c),
            "margin": margin, "noninferior_A_vs_B": lo > -margin}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--labels", nargs=2, default=["A", "B"]); ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--json")
    a = ap.parse_args()
    EA, EB = {}, {}
    for p in a.A.split(","):
        EA.update(episodes(p))
    for p in a.B.split(","):
        EB.update(episodes(p))
    r = {"A": a.labels[0], "B": a.labels[1], **compare(EA, EB, a.margin)}
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
