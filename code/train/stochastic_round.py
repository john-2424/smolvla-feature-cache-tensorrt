"""v3 · Part 1 · Config 5: STOCHASTIC-ROUNDING optimizer (weight-storage arm of H4, 2026-11-30).

What. Config 2's recipe exactly (bf16 action expert, bf16 compute, LeRobot's default TF32 setting, vision cache,
batch 48, LeRobot's AdamW with SmolVLA's hyperparameters), except HOW each bf16 weight is written after an update:
  - each real update, for every trainable bf16 weight: fp32 working copies = EXACT upcasts of the bf16 weight, its
    bf16 gradient (after LeRobot's clipping) and the two stored bf16 Adam moments; torch.optim.AdamW's single-tensor
    math runs on them in fp32 (torch 2.15 optim/adam.py: decay l.420, lerp l.457, mul/addcmul l.476, bias
    correction l.531-536, denom l.545, addcdiv l.547);
  - the new weight is written back to bf16 with UNBIASED STOCHASTIC ROUNDING (SR, E[round(x)] = x) instead of
    round-to-nearest-even (RNE). An update smaller than half a bf16 ulp is then applied with probability
    |update|/ulp instead of never, so small updates are kept IN EXPECTATION without any fp32 copy of the weights
    (Gupta et al., ICML 2015, "Deep learning with limited numerical precision", arXiv:1502.02551; Zamirai et al. 2020,
    arXiv:2010.06192, "Revisiting BFloat16 training": SR or Kahan summation on the weight update recovers fp32
    accuracy with pure 16-bit storage; Ozkara, Yu & Park, AISTATS 2025, arXiv:2502.20566, "Stochastic Rounding for LLM Training: Theory and Practice");
  - Adam moments: rounded back to bf16 with RNE and stored as bf16 tensors, exactly as config 2 stores them (its
    AdamW state is bf16 because the weights are) and as config 4m stores their values (moments_bf16=True). Why RNE
    and not SR for the moments: (1) H4 compares 2 vs 4 vs 4m vs 5 on WEIGHT storage only, so the moment rounding
    must match 2 and 4m; (2) the moments do not suffer the stagnation that SR fixes: with SmolVLA's betas
    (0.9, 0.95) each step moves m by 10% and v by 5% of the gap to the new value, far above bf16's relative
    half-ulp (2^-9 = 0.2%), whereas a weight moves by ~lr = 1e-4 relative per step, below that half-ulp.
No fp32 master copy (that is config 4m). Weights that are already fp32 in config 2 (5 projections, 16
cross-attention k/v layers) are optimised by torch's own AdamW step, unchanged, as in config 2.

Differences vs config 2, stated: (a) the weight write (SR vs RNE); (b) within one step the update arithmetic is fp32
(config 2's foreach AdamW rounds to bf16 after every elementwise op; same residual as config 4m). Differences vs config 4m: only the weight accumulator (bf16 + SR here, fp32 master + RNE there).
Weight decay: as in torch, p *= (1 - lr*wd) on the fp32 working copy; with SmolVLA's wd = 1e-10 the factor is 1.0 in
fp32 (and in bf16), so decay is a no-op in configs 2, 4m and 5 alike.

The SR bit trick (fp32 -> bf16). bf16 is the top 16 bits of an fp32 (same sign and 8-bit exponent, 7 of the 23
mantissa bits). For a finite x with |x| <= bf16 max, read x's 32 bits as an int, add r ~ U{0, ..., 2^16 - 1} and
clear the low 16 bits. Truncation is round-toward-zero of the magnitude; the add carries into bit 16 with probability
low16(x) / 2^16, which is exactly x's fractional position between its two bf16 neighbours, because inside a binade
the bit pattern is linear in |x| (a carry out of the mantissa lands on the next binade's first value, which is the
correct upper neighbour; the same holds across the subnormal/normal boundary). The sign is a separate bit (sign-
magnitude), so negative values round symmetrically and the rule is unbiased for both signs. Representable values have
low16 = 0 and never change; +-0 and +-inf too. NaN, +-inf and |x| > bf16 max (3.3895e38) are excluded from SR (a carry
could turn a NaN payload into inf, or a value just below 2^128 into inf) and converted with torch's RNE instead, so SR
never creates an inf or NaN that RNE would not. Reference implementation inspected: torchao's
`_fp32_to_bf16_sr` (pytorch/ao, torchao/optim/quant_utils.py, used by its bf16 AdamW with bf16_stochastic_round=True):
same 16 random bits, written as "round away from zero if rand < low16" (equivalent to add-then-truncate), with no
guard for NaN or the top binade (its comment notes the signed-int overflow); our mask above is that guard. Unit-tested in
test_stochastic_round.py (unbiasedness, exactness, signs, inf/NaN, the bf16-max edge).

Randomness: a DEDICATED torch.Generator on the weights' device, seeded from the run seed (sr_seed()), so (1) runs are
reproducible, and (2) the global RNG streams that LeRobot uses for data order and for the flow-matching noise/time
are untouched: at the same --seed, config 5 sees the same noise and batches as config 2 and 4m (paired seeds).
Checkpoints: the moments and step counts live in torch's own optimizer state (bf16, same keys as config 2), so the
saved optimizer state has config 2's format (evaluation/deployment follow config 2's path). NO RESUME (as config 4m,
master_copy.py): with --resume, LeRobot loads the optimizer state in resume_after_prepare (lerobot_train.py l.758 ->
common/train_utils.py l.596) BEFORE the first update_policy call, where install() runs and refuses non-empty state;
the SR generator state, PROBE.step and self.steps are not checkpointed either. A crashed config 5 run is retrained
from scratch (review wf fix-config5, 2026-11-30).

Hooking (train_lerobot_cached.py, V3_SR=1): install() patches the INNER torch optimizer's step (the one accelerate's
AcceleratedOptimizer.step calls only when gradient_state.sync_gradients is True, accelerate 1.16 optimizer.py
l.169-185; LeRobot's update_policy, lerobot_train.py l.275-283), so no-op micro-batch calls under gradient
accumulation never reach it and the step count matches the probe's. The launcher installs it on the first
update_policy call, before PROBE.wrap: with accelerate the order does not matter (the probe wraps the outer object);
without a wrapper (tests) it keeps the probe outermost. The unchanged-weight probe
(precision_probe.py), which wraps the OUTER step, snapshots weights and gradients before and classifies the bf16
model weights after the SR write: the same quantity config 2 WOULD show, but config 2's 20k runs never ran the probe
(train_config2.sh sets no V3_PROBE_EVERY; logs/c2_r*/ hold no probe.jsonl), so there is no config-2 per-update
series to compare with. Under SR the probe's "rounded_away" class means "SR picked the old value this step", not
deterministic erasure. LeRobot's zero_grad clears the bf16 gradients as in config 2 (they stay in the optimizer's
param groups).

Mechanism log (out_path, one JSON line per probe step). H4's comparators that DO exist: (a) `rne_would_change`, the
round-to-nearest counterfactual on config 5's own trajectory (what config 2's write would have done from the same
fp32 values); (b) config 4m's master.jsonl `bf16_changed`; (c) end-of-run drift from smolvla_base
(results/c4m_review/drift.py, CPU), already measured for c1/c2/c4/c4m. Fields: bf16_changed (SR write), the exact SR
expectation `sr_expected_changed` and its sd (sum of p_i and p_i(1 - p_i) from each value's bits: a direct on-GPU
check that the CUDA random stream gives unbiased SR, |z| should stay < 6), rne_would_change, fp32_update_nonzero.
Timing (review fix-config5): `sr_step_ms` = the SR math only on the probe step (the counting above is excluded:
CUDA events around the math of each tensor, counts accumulated on the device with one host sync at the end);
`sr_ms_nonprobe_mean` / `_n` = the SR loop's span on the non-probe steps since the previous record (two CUDA events
per step, no host sync), the like-for-like overhead number. The probe's own optimizer_step_ms for config 5 still
includes this counting (the SR step runs inside the probe's timed window; in 4m MasterCopy wraps outside it), so it
is NOT comparable with 4m's; compare per-update cost with LeRobot's updt_s on probe-free log windows. Config 5's
time/energy measure THIS implementation, a per-tensor eager loop (~20 small kernels x 129 tensors per update), not
SR as such (torchao's bf16 AdamW fuses SR into its kernel): label it "per-tensor eager SR (unfused)".
"""
import hashlib, json, time

import torch

BF16_MAX = float(torch.finfo(torch.bfloat16).max)  # 3.3895e38 = bits 0x7F7F0000
_LOW16_CLEAR = -65536  # 0xFFFF0000 as int32


def sr_seed(run_seed: int) -> int:
    """Seed of the SR generator, derived from the run seed (fixed salt, so it differs from LeRobot's own seeds)."""
    return int(hashlib.sha256(f"v3-config5-sr:{int(run_seed)}".encode()).hexdigest()[:15], 16)


def stochastic_round_bf16(x: torch.Tensor, generator: torch.Generator | None = None, noise: torch.Tensor | None = None):
    """fp32 tensor -> fp32 tensor holding the stochastically rounded bf16 values (exactly representable in bf16,
    except NaN/inf/|x| > bf16 max, which are left as x for torch's RNE conversion). `noise` (int32 in [0, 2^16)) can
    be passed to reuse the same random bits (tests); otherwise drawn from `generator` on x's device."""
    assert x.dtype == torch.float32, x.dtype
    if noise is None:
        noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, device=x.device, generator=generator)
    y = (x.view(torch.int32) + noise).bitwise_and_(_LOW16_CLEAR).view(torch.float32)
    ok = x.abs() <= BF16_MAX  # False for NaN, +-inf and values beyond bf16's range
    return torch.where(ok, y, x)


def stochastic_round_to_bf16_(dst: torch.Tensor, x: torch.Tensor, generator: torch.Generator | None = None):
    """Write SR(x) into the bf16 tensor `dst` (the copy is exact for SR values; RNE for the excluded ones)."""
    assert dst.dtype == torch.bfloat16
    dst.copy_(stochastic_round_bf16(x, generator))
    return dst


@torch.no_grad()
def adamw_fp32_step(p32, g32, m32, v32, step, lr, beta1, beta2, eps, weight_decay):
    """torch.optim.AdamW's single-tensor update (torch 2.15 optim/adam.py l.348-547, decoupled decay, amsgrad and
    maximize off), in place on fp32 tensors. `step` is the new (already incremented) step count."""
    if weight_decay != 0:
        p32.mul_(1 - lr * weight_decay)
    m32.lerp_(g32, 1 - beta1)
    v32.mul_(beta2).addcmul_(g32, g32, value=1 - beta2)
    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step
    step_size = lr / bias_correction1
    bias_correction2_sqrt = bias_correction2 ** 0.5
    denom = (v32.sqrt() / bias_correction2_sqrt).add_(eps)
    p32.addcdiv_(m32, denom, value=-step_size)
    return p32


def _scalar(x):
    return float(x) if torch.is_tensor(x) else x


def sr_change_prob(x: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    """Exact probability (float64) that SR(x) differs from the bf16 tensor `old`, per element, from x's bits:
    SR returns lo (x truncated toward zero) or hi (lo + 1 ulp away from zero; +65536 on the int32 bits, sign-magnitude)
    and picks hi with probability low16(x) / 2^16. Values excluded from SR (NaN/inf/|x| > bf16 max) use RNE (0 or 1)."""
    xb, w = x.view(torch.int32), old.float().view(torch.int32)
    lo = xb & _LOW16_CLEAR
    hi = lo + 65536
    low = (xb & 0xFFFF).double() / 65536
    p = torch.where(lo == w, low, torch.where(hi == w, 1 - low, torch.ones_like(low)))
    p = torch.where(low == 0, (lo != w).double(), p)  # representable x: SR(x) = x exactly
    rne = (x.to(torch.bfloat16).view(torch.int16) != old.view(torch.int16)).double()
    return torch.where(x.abs() <= BF16_MAX, p, rne)


class StochasticRoundingAdamW:
    def __init__(self, out_path=None, probe=None, run_seed=1000):
        self.out_path, self.probe, self.run_seed = out_path, probe, int(run_seed)
        self.seed = sr_seed(self.run_seed)
        self.params = {}     # id -> bf16 trainable weight handled here
        self.gens = {}       # device -> torch.Generator
        self.steps = 0       # real (sync) optimizer steps seen
        self.installed = False
        self._pending = []   # (start, end) timing marks of non-probe SR steps since the last record

    @staticmethod
    def _mark(cuda):
        """A timing mark: a CUDA event recorded on the current stream (no host sync) or perf_counter on CPU."""
        if cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    @staticmethod
    def _ms(a, b):
        return a.elapsed_time(b) if isinstance(a, torch.cuda.Event) else (b - a) * 1000

    def _gen(self, device):
        if device not in self.gens:
            self.gens[device] = torch.Generator(device=device).manual_seed(self.seed)
        return self.gens[device]

    def install(self, optimizer, names=None):
        """Patch the inner torch AdamW's step (works with or without accelerate's wrapper). Idempotent."""
        inner = getattr(optimizer, "optimizer", optimizer)
        if getattr(inner, "_v3_sr", False):
            return None
        assert isinstance(inner, torch.optim.AdamW), f"unexpected optimizer {type(inner).__name__}"
        assert not inner.state, ("the SR optimizer must be installed before the first optimizer step "
                                 "(config 5 does not support --resume: retrain a crashed run from scratch)")
        assert inner is not optimizer or not getattr(inner, "_v3_probe", False), \
            "without an accelerate wrapper, install SR BEFORE the probe wraps the optimizer (the probe must stay outermost)"
        for g in inner.param_groups:
            assert not g.get("amsgrad") and not g.get("maximize") and not g.get("capturable") \
                and not g.get("differentiable"), "only AdamW's default path (as LeRobot builds it) is supported"
            for p in g["params"]:
                if p.requires_grad and p.dtype == torch.bfloat16:
                    self.params[id(p)] = p
        names = names or {}
        orig = inner.step  # LeRobot's scheduler already wrapped it (torch lr_scheduler.py l.153-173)
        sr = self

        def step(closure=None):
            assert closure is None, "closures are not supported"
            # hide the SR weights' gradients so torch's own step (fp32 weights, config 2 path) skips them
            # (torch Adam._init_group only takes params with p.grad is not None)
            hidden = [(p, p.grad) for p in sr.params.values() if p.grad is not None]
            for p, _ in hidden:
                p.grad = None
            try:
                out = orig()
            finally:
                for p, gr in hidden:
                    p.grad = gr
            sr._sr_step(inner)
            return out

        if hasattr(orig, "_wrapped_by_lr_sched"):  # keep torch's scheduler-order check quiet (lr_scheduler.py l.256)
            step._wrapped_by_lr_sched = True
        inner.step = step
        inner._v3_sr = True
        self.installed = True
        return {"sr_tensors": len(self.params), "sr_numel": sum(p.numel() for p in self.params.values()),
                "run_seed": self.run_seed, "sr_seed": self.seed,
                "devices": sorted({str(p.device) for p in self.params.values()}),
                "names_sample": sorted(names.get(i, "?") for i in self.params)[:3]}

    @torch.no_grad()
    def _sr_step(self, inner):
        """One real optimizer step for the bf16 weights. Recording/timing never changes the math (tested)."""
        self.steps += 1
        timed = bool(self.out_path) and self.probe is not None
        record = timed and self.probe.when(self.probe.step)
        cuda = timed and any(p.is_cuda for p in self.params.values())
        spans = []           # record step: (start, end) marks around the SR math of each tensor (counting excluded)
        acc = {}             # device -> [int64 counts (changed, rne, nonzero), float64 (E[changed], Var[changed])]
        n = 0
        if timed and not record:
            t_start = self._mark(cuda)
        for group in inner.param_groups:
            lr, eps, wd = _scalar(group["lr"]), group["eps"], group["weight_decay"]
            beta1, beta2 = (_scalar(b) for b in group["betas"])
            for p in group["params"]:
                if id(p) not in self.params or p.grad is None:
                    continue
                if record:
                    a = self._mark(cuda)
                st = inner.state[p]
                if len(st) == 0:  # torch's lazy init (adam.py _init_group): CPU fp32 step, moments like the weight (bf16)
                    st["step"] = torch.tensor(0.0, dtype=torch.float32)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                p32, g32 = p.float(), p.grad.float()
                m32, v32 = st["exp_avg"].float(), st["exp_avg_sq"].float()
                adamw_fp32_step(p32, g32, m32, v32, st["step"].item(), lr, beta1, beta2, eps, wd)
                st["exp_avg"].copy_(m32)       # RNE, stored bf16 as in config 2 / 4m
                st["exp_avg_sq"].copy_(v32)
                y = stochastic_round_bf16(p32, self._gen(p.device))
                if record:  # counting on the device (no host sync), between the two timed spans; p still holds the old value
                    b = self._mark(cuda)
                    n += p.numel()
                    old16 = p.view(torch.int16)
                    ci, cf = acc.setdefault(p.device, [torch.zeros(3, dtype=torch.int64, device=p.device),
                                                       torch.zeros(2, dtype=torch.float64, device=p.device)])
                    ci += torch.stack([(y.to(torch.bfloat16).view(torch.int16) != old16).sum(),
                                       (p32.to(torch.bfloat16).view(torch.int16) != old16).sum(),
                                       (p32 != p.float()).sum()])
                    pc = sr_change_prob(p32, p)
                    cf += torch.stack([pc.sum(), (pc * (1 - pc)).sum()])
                    del pc
                    c = self._mark(cuda)
                p.copy_(y)
                if record:
                    spans += [(a, b), (c, self._mark(cuda))]
        if timed and not record and len(self._pending) < 5000:  # bounded (probe schedule is every 100 in config 5)
            self._pending.append((t_start, self._mark(cuda)))
        if record:
            if cuda:
                torch.cuda.synchronize()
            ci = sum(v[0].cpu() for v in acc.values()) if acc else torch.zeros(3, dtype=torch.int64)
            cf = sum(v[1].cpu() for v in acc.values()) if acc else torch.zeros(2, dtype=torch.float64)
            changed, rne_changed, update_nonzero = (int(v) for v in ci)
            exp, var = float(cf[0]), float(cf[1])
            nonprobe = [self._ms(s, e) for s, e in self._pending]
            self._pending = []
            with open(self.out_path, "a") as f:
                f.write(json.dumps({"step": self.steps, "probe_step": self.probe.step, "bf16_weights": n,
                                    "bf16_changed": changed, "bf16_changed_frac": changed / max(n, 1),
                                    "sr_expected_changed": round(exp, 2), "sr_change_sd": round(var ** 0.5, 3),
                                    "sr_change_z": round((changed - exp) / max(var ** 0.5, 1e-12), 3),
                                    "rne_would_change": rne_changed, "rne_would_change_frac": rne_changed / max(n, 1),
                                    "fp32_update_nonzero": update_nonzero,
                                    "sr_step_ms": round(sum(self._ms(s, e) for s, e in spans), 3),
                                    "sr_ms_nonprobe_mean": round(sum(nonprobe) / len(nonprobe), 3) if nonprobe else None,
                                    "sr_ms_nonprobe_max": round(max(nonprobe), 3) if nonprobe else None,
                                    "sr_ms_nonprobe_n": len(nonprobe),
                                    "timer": "cuda_events" if cuda else "cpu_perf_counter"}) + "\n")
