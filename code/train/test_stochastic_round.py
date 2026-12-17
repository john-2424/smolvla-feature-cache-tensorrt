"""v3 · Config 5 CPU tests for stochastic_round.py (and its launcher hook). No GPU: run with CUDA_VISIBLE_DEVICES="".
Usage:  CUDA_VISIBLE_DEVICES="" nice -n 19 python -I test_stochastic_round.py <out_dir> [<launcher_patched.py> <launcher_orig.py>]
Unit tests (always):
  1 exactness: every finite bf16 bit pattern (incl. +-0, subnormals, +-max) and +-inf is returned unchanged
  2 NaN stays NaN; |x| > bf16 max follows torch's RNE; the last binade below bf16 max never rounds to inf
  3 sign symmetry: SR(-x) == -SR(x) for the same random bits
  4 only the two bf16 neighbours of x are ever produced
  5 unbiasedness, exhaustive: over all 2^16 noise values the mean of SR(x) equals x EXACTLY (float64)
  6 unbiasedness, statistical: the seeded generator's mean of 4,096 draws is within 6 sigma of x for 2,000 x
  7 fp32 AdamW math == torch.optim.AdamW (foreach False and True) on fp32 tensors, bitwise, lr changing, 2 decays
  8 wrapper == torch.optim.AdamW on fp32 upcasts (moments RNE'd to bf16 between steps) + SR with the same seed
  9 tiny updates: fraction of changed weights ~ mean |update|/ulp under SR, 0 under RNE; reproducible seeds
Composition tests (when the two launcher paths are given; each in its own subprocess, LeRobot's real
update_policy + accelerate with gradient_accumulation_steps=2, 4 micro-batches = 2 updates, probe every step):
  10 patched launcher, V3_SR=1: final weights == an independent reference (grads, clip, fp32 AdamW, SR); SR and
     probe count 2 steps; probe's changed counts == sr.jsonl; no scheduler warning
  11 patched launcher with V3_SR off == original launcher (weights bitwise, probe records) -> earlier configs unchanged
  12 (review fix-config5) recording is side-effect free (weights/state bitwise equal with and without sr.jsonl);
     non-probe timing count per record; sr_change_prob == the independent p_change; |z| small; invariants
Smoke gate (GPU smoke run of train_config5.sh with V3_ROUNDTRIP=1; no torch needed, exit 0 = pass):
  python -I test_stochastic_round.py --gate <smoke log dir>
"""
import json, math, os, subprocess, sys, warnings

sys.stdout.reconfigure(encoding="utf-8")
EXPERT_BF16, EXPERT_FP32, SR_TENSORS = 96607440, 1638400, 129  # SmolVLA's action expert (census of c2/c4m, smoke_gate_4m.py)


def gate(d):
    """Config 5 smoke gate (replaces an adapted smoke_gate_4m.py): SR installed on exactly the bf16 expert weights on
    cuda:0; no master copy; probe sees bf16 + fp32 expert groups; sr.jsonl has one line per probe step (no stale lines
    from an earlier attempt), the probe's changed count == SR's own count, SR's change count is within 6 sd of its exact
    expectation (unbiased CUDA SR), invariants hold, non-probe timing was collected; checkpoints reload with the same loss."""
    fails = []
    J = lambda f: [json.loads(l) for l in open(os.path.join(d, f))] if os.path.exists(os.path.join(d, f)) else []
    c = json.load(open(os.path.join(d, "census.json")))
    cen = c["census_at_first_step"]
    if cen.get("trainable:expert:bfloat16", {}).get("numel") != EXPERT_BF16:
        fails.append("model expert not bf16: " + json.dumps(cen))
    other = [k for k in cen if k.startswith("trainable:") and k.endswith(":bfloat16") and k != "trainable:expert:bfloat16"]
    if other or "master_copy" in c:
        fails.append(f"unexpected bf16 trainables {other} or a master copy")
    sr = c.get("stochastic_rounding") or {}
    if (sr.get("sr_tensors"), sr.get("sr_numel"), sr.get("devices")) != (SR_TENSORS, EXPERT_BF16, ["cuda:0"]):
        fails.append(f"stochastic_rounding {sr}")
    pr, rec, rt = J("probe.jsonl"), J("sr.jsonl"), J("roundtrip.jsonl")
    if not pr or pr[-1].get("probe_version") != 2:
        fails.append("no probe v2 records")
    else:
        g = pr[-1]["groups"]
        if g.get("expert:bfloat16", {}).get("n") != EXPERT_BF16 or g.get("expert:float32", {}).get("n") != EXPERT_FP32:
            fails.append("probe groups " + json.dumps({k: v.get("n") for k, v in g.items()}))
    ps, ss = [p["step"] for p in pr], [r["probe_step"] for r in rec]
    if not rec or ss != ps or len(set(ss)) != len(ss):
        fails.append(f"sr.jsonl steps {ss} vs probe steps {ps}")
    pc = {p["step"]: p["groups"].get("expert:bfloat16", {}).get("changed") for p in pr}
    for r in rec:
        bad = [k for k, ok in (("n", r["bf16_weights"] == EXPERT_BF16), ("changed>0", r["bf16_changed"] > 0),
                               ("probe==sr", pc.get(r["probe_step"]) == r["bf16_changed"]),
                               ("|z|<6", abs(r["sr_change_z"]) < 6),
                               ("nonzero>=changed,rne", r["fp32_update_nonzero"] >= max(r["bf16_changed"], r["rne_would_change"])),
                               ("cuda_events", r["timer"] == "cuda_events")) if not ok]
        if bad:
            fails.append(f"sr.jsonl step {r['probe_step']}: {bad}")
    if not any(r["sr_ms_nonprobe_n"] > 0 for r in rec):
        fails.append("no non-probe SR timing collected")
    if not rt or any(abs(r["loss_in_memory"] - r["loss_reloaded_as_loaded"]) > 1e-3 * abs(r["loss_in_memory"]) for r in rt):
        fails.append(f"round-trip {[(r['loss_in_memory'], r['loss_reloaded_as_loaded']) for r in rt]}")
    print(json.dumps({"pass": not fails, "fails": fails, "probe_steps": ps,
                      "sr": [{k: r[k] for k in ("probe_step", "bf16_changed_frac", "rne_would_change_frac", "sr_change_z",
                                                "sr_step_ms", "sr_ms_nonprobe_mean", "sr_ms_nonprobe_n")} for r in rec],
                      "roundtrip": [(r["loss_in_memory"], r["loss_reloaded_as_loaded"]) for r in rt]}))
    return 1 if fails else 0


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--gate":
    sys.exit(gate(sys.argv[2]))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from stochastic_round import (BF16_MAX, StochasticRoundingAdamW, adamw_fp32_step, sr_change_prob,  # noqa: E402
                              sr_seed, stochastic_round_bf16)

torch.set_num_threads(min(8, os.cpu_count() or 1))
R = {}
HP = dict(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)  # SmolVLA's AdamW preset (configuration_smolvla.py l.74-79)


def bits16(t):
    return t.to(torch.bfloat16).view(torch.int16)


def ulp_bf16(x):
    """Spacing of bf16 at |x| (towards larger magnitude), for normal and subnormal x."""
    e = torch.floor(torch.log2(x.abs().double())).clamp(min=-126)
    return torch.exp2(e - 7)


def p_change(x, w):
    """Exact probability that SR(x) differs from the bf16 weight w, for |x - w| < one ulp: SR rounds away from zero
    with probability low16(x) / 2^16 (stochastic_round.py docstring)."""
    xb = x.view(torch.int32)
    low = (xb & 0xFFFF).double() / 65536
    return torch.where((xb & -65536) == w.float().view(torch.int32), low, 1 - low)


def check(name, ok, **info):
    R[name] = {"pass": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, default=str), flush=True)


def t1_exact():
    allbits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    x = allbits.float()
    finite = ~torch.isnan(x)
    g = torch.Generator().manual_seed(1)
    y = stochastic_round_bf16(x, g)
    same = (bits16(y) == allbits.view(torch.int16)) | ~finite
    check("1_exact_representable", bool(same.all()), patterns=int(finite.sum()), mismatches=int((~same).sum()))


def t2_nan_inf_range():
    g = torch.Generator().manual_seed(2)
    nan_bits = torch.tensor([0x7FC00000, 0x7F800001, 0x7FFFFFFF, -1, -4194304, 0x7F80FFFF], dtype=torch.int32)
    nans = nan_bits.view(torch.float32).repeat(1000)
    y = stochastic_round_bf16(nans, g)
    ok_nan = bool(torch.isnan(y.to(torch.bfloat16)).all())
    big = torch.tensor([0x7F7F0001, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF], dtype=torch.int32).view(torch.float32)
    big = torch.cat([big, -big]).repeat(1000)
    ok_big = bool(torch.equal(bits16(stochastic_round_bf16(big, g)), bits16(big)))
    edge = torch.tensor([0x7F7EFFFF, 0x7F7E8000, 0x7F7E0001], dtype=torch.int32).view(torch.float32)
    edge = torch.cat([edge, -edge]).repeat(20000)
    ye = stochastic_round_bf16(edge, g).to(torch.bfloat16)
    ok_edge = bool(torch.isfinite(ye).all()) and bool((ye.float().abs() <= BF16_MAX).all())
    up_frac = float((ye.float().abs() == BF16_MAX).double().mean())
    infs = torch.tensor([float("inf"), -float("inf")]).repeat(1000)
    ok_inf = bool(torch.equal(stochastic_round_bf16(infs, g), infs))
    check("2_nan_inf_range", ok_nan and ok_big and ok_edge and ok_inf, nan_stays_nan=ok_nan,
          beyond_max_equals_rne=ok_big, below_max_never_inf=ok_edge, rounded_to_max_frac=round(up_frac, 4),
          inf_kept=ok_inf)


def t3_sign():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(200000) * torch.exp2(torch.randint(-140, 120, (200000,)).float())
    x = x[torch.isfinite(x)]
    noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, generator=g)
    a = stochastic_round_bf16(x, noise=noise)
    b = stochastic_round_bf16(-x, noise=noise)
    check("3_sign_symmetry", bool(torch.equal(bits16(-a), bits16(b))), n=int(x.numel()))


def t4_neighbours():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(500000) * torch.exp2(torch.randint(-140, 120, (500000,)).float())
    x = x[torch.isfinite(x) & (x.abs() <= BF16_MAX)]
    y = stochastic_round_bf16(x, g)
    lo = (x.view(torch.int32) & -65536).view(torch.float32)           # toward zero
    hi = lo + torch.sign(x) * ulp_bf16(lo + (lo == 0) * x).float()   # away from zero
    hi = torch.where((x.view(torch.int32) & 0xFFFF) == 0, lo, hi)
    ok = (y == lo) | (y == hi)
    check("4_only_two_neighbours", bool(ok.all()), n=int(x.numel()), bad=int((~ok).sum()))


def t5_exhaustive():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(256) * torch.exp2(torch.randint(-135, 100, (256,)).float())
    x = torch.cat([x, torch.tensor([1.0 + 2 ** -20, -(1.0 + 2 ** -20), 2.0 - 2 ** -23, -(2.0 - 2 ** -23),
                                    1e-39, -1e-39, 2 ** -126 - 2 ** -149])])  # a subnormal pair and the subnormal/normal edge
    x = x[torch.isfinite(x) & (x.abs() <= BF16_MAX * 0.5)]
    noise = torch.arange(1 << 16, dtype=torch.int32)
    worst = 0.0
    ok = True
    for xi in x:
        y = stochastic_round_bf16(xi.expand(1 << 16).contiguous(), noise=noise).double()
        mean = y.sum() / (1 << 16)
        ok &= bool(mean == xi.double())
        worst = max(worst, float(((mean - xi.double()) / xi.double()).abs()))
    check("5_unbiased_exhaustive", ok, n_values=int(x.numel()), worst_rel_err=worst)


def t6_statistical():
    g = torch.Generator().manual_seed(6)
    n, k = 2000, 4096
    x = torch.randn(n) * torch.exp2(torch.randint(-130, 60, (n,)).float())
    x = x[x != 0]
    y = stochastic_round_bf16(x.repeat_interleave(k), g).double().view(-1, k)
    lo = (x.view(torch.int32) & -65536).view(torch.float32).double()
    u = ulp_bf16(lo + (lo == 0) * x.double())
    p = ((x.double() - lo).abs() / u).clamp(0, 1)
    sd = u * torch.sqrt(p * (1 - p) / k)
    z = (y.mean(1) - x.double()) / sd.clamp(min=1e-300)
    z = z[p > 0]
    check("6_unbiased_statistical", bool(z.abs().max() < 6), n_values=int(z.numel()), draws_each=k,
          max_abs_z=round(float(z.abs().max()), 3), mean_z=round(float(z.mean()), 4), var_z=round(float(z.var()), 4))


def t7_adamw_math():
    torch.manual_seed(7)
    res = {}
    ok = True
    for wd in (1e-10, 1e-2):
        for foreach in (False, True):
            shapes = [(64, 33), (7,), (5, 4, 3)]
            ps = [torch.randn(s) for s in shapes]
            ref = [torch.nn.Parameter(p.clone()) for p in ps]
            opt = torch.optim.AdamW(ref, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd, foreach=foreach)
            mine = [p.clone() for p in ps]
            ms = [torch.zeros_like(p) for p in ps]; vs = [torch.zeros_like(p) for p in ps]
            for t in range(1, 7):
                lr = 1e-3 * (1 - 0.1 * t)
                for gr in opt.param_groups:
                    gr["lr"] = lr
                grads = [torch.randn(s) * 10 ** float(torch.randint(-6, 1, ())) for s in shapes]
                for r, g in zip(ref, grads):
                    r.grad = g.clone()
                opt.step()
                for i in range(len(ps)):
                    adamw_fp32_step(mine[i], grads[i], ms[i], vs[i], float(t), lr, 0.9, 0.95, 1e-8, wd)
            eq = all(torch.equal(mine[i], ref[i].detach()) and torch.equal(ms[i], opt.state[ref[i]]["exp_avg"])
                     and torch.equal(vs[i], opt.state[ref[i]]["exp_avg_sq"]) for i in range(len(ps)))
            mad = max(float((mine[i] - ref[i].detach()).abs().max()) for i in range(len(ps)))
            res[f"wd={wd},foreach={foreach}"] = {"bitwise_equal": eq, "max_abs_diff": mad}
            ok &= eq
    check("7_fp32_adamw_equals_torch", ok, **res)


def t8_wrapper_vs_reference():
    torch.manual_seed(8)
    shapes = [(128, 64), (64,), (32, 16)]
    w0 = [((torch.rand(s) * 0.75 + 0.25) * torch.sign(torch.randn(s))).to(torch.bfloat16) for s in shapes]
    model = [torch.nn.Parameter(w.clone()) for w in w0]
    fp32p = torch.nn.Parameter(torch.randn(10))
    opt = torch.optim.AdamW([{"params": model + [fp32p]}], **HP)
    sr = StochasticRoundingAdamW(run_seed=1234)
    info = sr.install(opt)
    ref = [torch.nn.Parameter(w.float().clone()) for w in w0]
    ref32 = torch.nn.Parameter(fp32p.detach().clone())
    ropt = torch.optim.AdamW(ref + [ref32], **HP)
    gen = torch.Generator().manual_seed(sr_seed(1234))
    ok = True
    for t in range(1, 6):
        lr = HP["lr"] * (1 - 0.15 * t)
        for o in (opt, ropt):
            o.param_groups[0]["lr"] = lr
        grads = [(torch.randn(s) * 1e-2).to(torch.bfloat16) for s in shapes]
        g32 = torch.randn(10)
        for p, g in zip(model, grads):
            p.grad = g.clone()
        fp32p.grad = g32.clone()
        for r, g in zip(ref, grads):
            r.grad = g.float()
        ref32.grad = g32.clone()
        opt.step()
        ropt.step()
        with torch.no_grad():
            for r in ref:
                st = ropt.state[r]
                st["exp_avg"].copy_(st["exp_avg"].to(torch.bfloat16)); st["exp_avg_sq"].copy_(st["exp_avg_sq"].to(torch.bfloat16))
                r.copy_(stochastic_round_bf16(r.detach().clone(), gen).to(torch.bfloat16).float())
        for p, r in zip(model, ref):
            st, rs = opt.state[p], ropt.state[r]
            ok &= torch.equal(p.detach().float(), r.detach()) and torch.equal(st["exp_avg"].float(), rs["exp_avg"]) \
                and torch.equal(st["exp_avg_sq"].float(), rs["exp_avg_sq"]) and st["exp_avg"].dtype == torch.bfloat16 \
                and float(st["step"]) == t
        ok &= torch.equal(fp32p.detach(), ref32.detach())
        opt.zero_grad(); ropt.zero_grad()
    check("8_wrapper_equals_torch_adamw_plus_sr", bool(ok), install=info, steps=5)


def t9_tiny_updates():
    torch.manual_seed(9)
    n = 1 << 20
    w = ((torch.rand(n) + 1.0) * torch.sign(torch.randn(n))).to(torch.bfloat16)  # |w| in [1, 2): ulp = 2^-7
    delta = torch.randn(n) * 1e-4
    x = w.float() + delta
    ratio = ((x - w.float()).abs().double() / 2 ** -7)  # |update| / ulp (ulp = 2^-7 except just below |w| = 1)
    pc = p_change(x, w)
    g = torch.Generator().manual_seed(9)
    sr_changed = (bits16(stochastic_round_bf16(x, g)) != w.view(torch.int16)).double()
    rne_changed = (bits16(x) != w.view(torch.int16)).double()
    exp = float(pc.mean()); got = float(sr_changed.mean())
    sd = math.sqrt(float((pc * (1 - pc)).sum())) / n
    ok_frac = abs(got - exp) < 6 * sd and float(rne_changed.sum()) == 0
    # a real AdamW step through the wrapper, lr 1e-4, |w| in [0.25, 1): the JSONL record and the RNE counterfactual
    class _Probe:
        step = 1
        when = staticmethod(lambda s: True)
    w2 = ((torch.rand(4096, 64) * 0.75 + 0.25) * torch.sign(torch.randn(4096, 64))).to(torch.bfloat16)
    p = torch.nn.Parameter(w2.clone()); p.grad = torch.randn_like(w2) * 1e-3
    out = os.path.join(OUT, "t9_sr.jsonl")
    if os.path.exists(out):
        os.remove(out)
    opt = torch.optim.AdamW([p], **HP)
    StochasticRoundingAdamW(out, _Probe(), run_seed=1000).install(opt)
    opt.step()
    rec = json.loads(open(out).read().splitlines()[0])
    # first Adam step: |u| = lr * |g| / (|g| + eps) ~ lr, so the SR change rate ~ mean(lr / ulp(w)); exact expectation
    # from the fp32 update recomputed independently with adamw_fp32_step
    x2 = w2.float().clone()
    adamw_fp32_step(x2, p.grad.float(), torch.zeros_like(x2), torch.zeros_like(x2), 1.0, HP["lr"], 0.9, 0.95, 1e-8, 1e-10)
    pc2 = p_change(x2, w2)
    exp2 = float(pc2.mean()); approx2 = float((HP["lr"] / ulp_bf16(w2.float())).mean())
    sd2 = math.sqrt(float((pc2 * (1 - pc2)).sum())) / w2.numel()
    ok_rec = abs(rec["bf16_changed_frac"] - exp2) < 6 * sd2 and rec["rne_would_change"] == 0 \
        and rec["bf16_changed"] == int((p.detach().view(torch.int16) != w2.view(torch.int16)).sum()) \
        and abs(rec["sr_expected_changed"] - exp2 * w2.numel()) < 0.01 + 1e-9 * w2.numel() and abs(rec["sr_change_z"]) < 6
    # reproducibility: same seed -> identical; different seed -> different
    def run(seed):
        q = torch.nn.Parameter(w2.clone()); q.grad = torch.randn(w2.shape, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
        o = torch.optim.AdamW([q], **HP); StochasticRoundingAdamW(run_seed=seed).install(o)
        for _ in range(3):
            o.step()
        return q.detach().clone()
    a, b, c = run(1000), run(1000), run(1001)
    ok_rep = torch.equal(a, b) and not torch.equal(a, c)
    check("9_tiny_updates_and_seeds", ok_frac and ok_rec and ok_rep,
          sr_changed_frac=round(got, 6), expected_frac_exact=round(exp, 6), mean_update_over_ulp=round(float(ratio.mean()), 6),
          rne_changed=int(rne_changed.sum()), adamw_step_record=rec, adamw_expected_frac=round(exp2, 5),
          adamw_lr_over_ulp=round(approx2, 5), same_seed_identical=bool(torch.equal(a, b)),
          other_seed_differs=bool(not torch.equal(a, c)))


def t12_recording_side_effect_free():
    """Review fix-config5: the counting/timing on probe steps must not change weights, moments or the SR stream;
    each record counts the non-probe steps since the previous one; sr_change_prob == p_change (independent)."""
    torch.manual_seed(12)
    shapes = [(256, 128), (128,), (64, 32)]
    w0 = [((torch.rand(s) * 0.75 + 0.25) * torch.sign(torch.randn(s))).to(torch.bfloat16) for s in shapes]
    gg = torch.Generator().manual_seed(13)
    grads = [[(torch.randn(s, generator=gg) * 1e-2).to(torch.bfloat16) for s in shapes] for _ in range(7)]

    class _P:
        step = 0
        when = staticmethod(lambda s: s % 3 == 0)

    def run(out):
        ps = [torch.nn.Parameter(w.clone()) for w in w0]
        o = torch.optim.AdamW(ps, **HP)
        pr = _P()
        StochasticRoundingAdamW(out, pr, run_seed=77).install(o)
        for t in range(7):
            pr.step += 1  # the probe's wrapper increments its step before the inner step runs
            for p, g in zip(ps, grads[t]):
                p.grad = g.clone()
            o.step()
        return [p.detach().clone() for p in ps], [{k: v.clone() for k, v in o.state[p].items()} for p in ps]

    out = os.path.join(OUT, "t12_sr.jsonl")
    if os.path.exists(out):
        os.remove(out)
    wa, sa = run(out)
    wb, sb = run(None)
    same = all(torch.equal(a, b) for a, b in zip(wa, wb)) and all(
        torch.equal(x[k], y[k]) for x, y in zip(sa, sb) for k in x)
    recs = [json.loads(l) for l in open(out)]
    ok_recs = [r["probe_step"] for r in recs] == [3, 6] and [r["sr_ms_nonprobe_n"] for r in recs] == [2, 2] \
        and all(r["sr_step_ms"] > 0 and r["sr_ms_nonprobe_mean"] > 0 and abs(r["sr_change_z"]) < 6
                and r["fp32_update_nonzero"] >= max(r["bf16_changed"], r["rne_would_change"]) for r in recs)
    # sr_change_prob vs the test's own p_change (valid for |x - w| < 1 ulp) and a forced >1-ulp case (p = 1)
    w = ((torch.rand(1 << 16) + 1.0) * torch.sign(torch.randn(1 << 16))).to(torch.bfloat16)
    x = w.float() + torch.randn(1 << 16) * 5e-4      # < 1 ulp (2^-8 just below |w| = 1, 2^-7 above) at > 7 sigma
    far = w.float() + torch.sign(w.float()) * 0.05   # > 6 ulps away (ulp 2^-7 = 0.0078)
    ok_prob = torch.equal(sr_change_prob(x, w), p_change(x, w)) \
        and bool((sr_change_prob(far, w) == 1).all()) and bool((sr_change_prob(w.float(), w) == 0).all())
    check("12_recording_side_effect_free_and_counts", same and ok_recs and ok_prob, weights_state_identical=same,
          records=[{k: r[k] for k in ("probe_step", "sr_ms_nonprobe_n", "sr_step_ms", "sr_change_z", "bf16_changed",
                                      "sr_expected_changed")} for r in recs], change_prob_matches=ok_prob)


# ---------------------------------------------------------------- composition with the launcher (subprocesses)
def build_tiny():
    torch.manual_seed(11)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_expert = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 16))
            self.unused = torch.nn.Linear(4, 4)                 # trainable bf16 weights without a gradient
            self.frozen = torch.nn.Linear(16, 16)               # frozen bf16 (as the VLM)
            self.action_out_proj = torch.nn.Linear(16, 8)       # stays fp32 (as SmolVLA's projections)

        def forward(self, batch):
            h = self.frozen(batch["x"].to(torch.bfloat16))
            h = self.lm_expert(h)
            out = self.action_out_proj(h.float())
            return torch.nn.functional.mse_loss(out, batch["action"]), {}

    m = Tiny()
    with torch.no_grad():
        for mod in (m.lm_expert, m.unused, m.frozen):
            for p in mod.parameters():
                p.copy_((torch.rand_like(p) * 0.75 + 0.25) * torch.sign(torch.randn_like(p)))
        m.lm_expert.to(torch.bfloat16); m.unused.to(torch.bfloat16); m.frozen.to(torch.bfloat16)
    m.frozen.requires_grad_(False)
    gb = torch.Generator().manual_seed(12)
    batches = [{"x": torch.randn(8, 16, generator=gb), "action": torch.randn(8, 8, generator=gb)} for _ in range(4)]
    return m, batches


def compose_child(mode, launcher, out_dir):
    """Runs in a subprocess: import a launcher copy, train 4 micro-batches with accumulation 2 via LeRobot's
    update_policy (through the launcher's update_policy_v3), save weights/state."""
    import importlib.util
    from types import SimpleNamespace
    os.environ.update({"V3_NO_CACHE": "1", "V3_RENAME": "{}", "V3_PROBE_EVERY": "1",
                       "V3_PROBE_OUT": os.path.join(out_dir, f"{mode}_probe.jsonl"),
                       "V3_CENSUS_OUT": os.path.join(out_dir, f"{mode}_census.json")})
    if mode == "patched_sr":
        os.environ.update({"V3_SR": "1", "V3_SR_SEED": "1000", "V3_SR_OUT": os.path.join(out_dir, f"{mode}_sr.jsonl")})
    for k in ("probe", "sr"):
        f = os.path.join(out_dir, f"{mode}_{k}.jsonl")
        if os.path.exists(f):
            os.remove(f)
    spec = importlib.util.spec_from_file_location("v3_launcher", launcher)
    L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
    from accelerate import Accelerator
    from lerobot.optim.optimizers import AdamWConfig
    acc = Accelerator(cpu=True, gradient_accumulation_steps=2, mixed_precision="no")
    model, batches = build_tiny()
    opt = AdamWConfig(lr=HP["lr"], betas=HP["betas"], eps=HP["eps"], weight_decay=HP["weight_decay"],
                      grad_clip_norm=10.0).build([p for p in model.parameters() if p.requires_grad])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - 0.2 * s)
    model, opt, sched = acc.prepare(model, opt, sched)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for b in batches:
            L.update_policy_v3(SimpleNamespace(metrics={}), model, b, opt, 10.0, accelerator=acc, lr_scheduler=sched)
    inner = getattr(opt, "optimizer", opt)
    state = {n: p.detach().clone() for n, p in model.named_parameters()}
    st = {n: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inner.state[p].items()}
          for n, p in model.named_parameters() if p in inner.state}
    torch.save({"params": state, "opt_state": st,
                "sr_steps": None if getattr(L, "SR", None) is None else L.SR.steps,
                "probe_steps": L.PROBE.step, "lr_after": inner.param_groups[0]["lr"],
                "sched_warnings": [str(w.message) for w in wl if "lr_scheduler" in str(w.message) or "optimizer.step" in str(w.message)]},
               os.path.join(out_dir, f"{mode}.pt"))
    print(f"[child {mode}] done", flush=True)


def reference_sr(out_dir):
    """Independent reference for 'patched_sr': same tiny model and batches, loss/2 per micro-batch (accelerate),
    torch clip_grad_norm_, then fp32 torch AdamW on upcasts (moments RNE'd to bf16) + SR, same generator seed."""
    model, batches = build_tiny()
    tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    bf = [(n, p) for n, p in tr if p.dtype == torch.bfloat16]
    f32 = [(n, p) for n, p in tr if p.dtype == torch.float32]
    up = {n: torch.nn.Parameter(p.detach().float().clone()) for n, p in bf}
    o32 = torch.optim.AdamW([p for _, p in f32], **HP)
    oup = torch.optim.AdamW([up[n] for n, _ in bf], **HP)
    gen = torch.Generator().manual_seed(sr_seed(1000))
    order = [n for n, p in tr]  # the optimizer's param order = model.parameters() order (requires_grad only)
    for k in range(2):
        lr = HP["lr"] * (1.0 - 0.2 * k)
        for o in (o32, oup):
            o.param_groups[0]["lr"] = lr
        for b in batches[2 * k: 2 * k + 2]:
            loss, _ = model(b)
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        o32.step()
        for n, p in bf:
            up[n].grad = None if p.grad is None else p.grad.float()
        oup.step()
        with torch.no_grad():
            for n in order:
                if n not in up or up[n].grad is None:
                    continue
                st = oup.state[up[n]]
                st["exp_avg"].copy_(st["exp_avg"].to(torch.bfloat16)); st["exp_avg_sq"].copy_(st["exp_avg_sq"].to(torch.bfloat16))
                y = stochastic_round_bf16(up[n].detach().clone(), gen).to(torch.bfloat16)
                dict(bf)[n].copy_(y); up[n].copy_(y.float())
        model.zero_grad(set_to_none=True); o32.zero_grad(); oup.zero_grad()
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def t10_t11(patched, orig):
    for mode, path in (("patched_sr", patched), ("patched_off", patched), ("orig_off", orig)):
        env = {k: v for k, v in os.environ.items() if not k.startswith("V3_")}
        env["CUDA_VISIBLE_DEVICES"] = ""
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", mode, path, OUT], env=env,
                           capture_output=True, text=True)
        open(os.path.join(OUT, f"{mode}.log"), "w").write(r.stdout + "\n" + r.stderr)
        if r.returncode != 0:
            check(f"child_{mode}", False, rc=r.returncode, tail=r.stderr[-1500:])
            return
    sr_, off, org = (torch.load(os.path.join(OUT, f"{m}.pt")) for m in ("patched_sr", "patched_off", "orig_off"))
    ref = reference_sr(OUT)
    eq = {n: torch.equal(sr_["params"][n], ref[n]) for n in ref}
    probe = [json.loads(l) for l in open(os.path.join(OUT, "patched_sr_probe.jsonl"))]
    srj = [json.loads(l) for l in open(os.path.join(OUT, "patched_sr_sr.jsonl"))]
    pc = [p["groups"]["expert:bfloat16"]["changed"] for p in probe]
    sc = [s["bf16_changed"] for s in srj]
    bf_state = {n: (str(s["exp_avg"].dtype), float(s["step"])) for n, s in sr_["opt_state"].items()}
    ok10 = all(eq.values()) and sr_["sr_steps"] == 2 and sr_["probe_steps"] == 2 and pc == sc and len(probe) == 2 \
        and all(s["sr_ms_nonprobe_n"] == 0 and abs(s["sr_change_z"]) < 6 for s in srj) \
        and not sr_["sched_warnings"] and all(v[1] == 2.0 for v in bf_state.values()) \
        and "unused.weight" not in sr_["opt_state"] \
        and all(v[0] == "torch.bfloat16" for n, v in bf_state.items() if "lm_expert" in n)
    check("10_launcher_sr_composes_with_probe_and_accumulation", ok10, params_equal_reference=eq,
          sr_steps=sr_["sr_steps"], probe_steps=sr_["probe_steps"], probe_changed=pc, sr_jsonl_changed=sc,
          sr_jsonl=srj, opt_state=bf_state, sched_warnings=sr_["sched_warnings"],
          probe_expert_bf16_last=probe[-1]["groups"]["expert:bfloat16"])
    po = [json.loads(l) for l in open(os.path.join(OUT, "patched_off_probe.jsonl"))]
    oo = [json.loads(l) for l in open(os.path.join(OUT, "orig_off_probe.jsonl"))]
    strip = lambda recs: [{k: v for k, v in r.items() if k not in ("probe_ms", "optimizer_step_ms")} for r in recs]
    same_w = all(torch.equal(off["params"][n], org["params"][n]) for n in org["params"])
    ok11 = same_w and strip(po) == strip(oo) and off["sr_steps"] is None and not os.path.exists(os.path.join(OUT, "patched_off_sr.jsonl"))
    unchanged = lambda recs: recs[-1]["groups"]["expert:bfloat16"]["unchanged_frac"]
    check("11_switch_off_is_bit_identical", ok11, weights_identical=same_w, probe_identical=strip(po) == strip(oo),
          config2_path_unchanged_frac=unchanged(oo), sr_unchanged_frac=unchanged(probe))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        OUT = sys.argv[4]
        compose_child(sys.argv[2], sys.argv[3], OUT)
        sys.exit(0)
    OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    print(json.dumps({"torch": torch.__version__, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "cuda_available": torch.cuda.is_available()}), flush=True)
    for t in (t1_exact, t2_nan_inf_range, t3_sign, t4_neighbours, t5_exhaustive, t6_statistical, t7_adamw_math,
              t8_wrapper_vs_reference, t9_tiny_updates, t12_recording_side_effect_free):
        try:
            t()
        except Exception as e:  # report and continue
            import traceback
            check(t.__name__, False, error=repr(e), tb=traceback.format_exc()[-1500:])
    if len(sys.argv) >= 4:
        t10_t11(sys.argv[2], sys.argv[3])
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=str)
    print(json.dumps({"all_pass": all(v["pass"] for v in R.values()), "n": len(R),
                      "failed": [k for k, v in R.items() if not v["pass"]]}), flush=True)
    sys.exit(0 if all(v["pass"] for v in R.values()) else 1)
