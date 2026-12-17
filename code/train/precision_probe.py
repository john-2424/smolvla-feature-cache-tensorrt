"""v3 · Part 1 · Unchanged-weight probe with the three-way split of LeRobot issue #5099 (H4 mechanism).

On selected optimizer steps it snapshots every trainable weight, lets the real optimizer step run
unchanged, and classifies every element that came out BIT-IDENTICAL:
  no_gradient   the element's gradient is exactly 0 (or the tensor has no gradient at all)
  zero_update   gradient != 0 but the AdamW update computed in FP32 is exactly 0 (underflow)
  rounded_away  gradient != 0 and the FP32 update is != 0, yet the stored weight did not change:
                the update was smaller than half a unit in the last place of the storage format
                (bf16 keeps 8 significant bits, fp32 24) and rounding erased it
Elements that changed are counted as `changed`. Counts are per parameter group (see `group_of`).

The FP32 update is rebuilt from the optimizer's own post-step state, using torch.optim.AdamW's math
(decoupled weight decay, bias-corrected moments):
  u = - (lr / (1 - b1^t)) * m / (sqrt(v) / sqrt(1 - b2^t) + eps)   [ - lr*wd*p0 only if (1 - lr*wd) is
  representable in the weight's dtype; with SmolVLA's wd = 1e-10 it rounds to 1.0, so torch applies no decay]
m and v are read as stored (bf16 for bf16 weights), so u is the update the optimizer intended to the
precision its state allows; only the final write into the weight's storage format is tested.
Also logged: the median and 10th/90th percentiles of |u| / ulp(p0) on a fixed random 1% of each tensor
(proportional, so the pooled quantiles estimate per-element values), restricted to elements with g != 0 and
p0 != 0 (the population the three-way counts classify), with the sample count. ulp = spacing of the storage
format at p0; values below 0.5 are rounded away under round-to-nearest.
Version 2 (2026-11-27): v1 sampled a fixed 20,000 per tensor without the g != 0
filter (biased by small padded tensors) and always added the decay term (so zero_update could not fire).

Reads only: weights, gradients and optimizer state; writes one JSON line per probe to `out_path`.
Cost: one clone of the trainable weights per probe (about 0.2-0.4 GB on the GPU for ~100 M weights).
Refs: S. Singh, arXiv:2610.31859 (2026); LeRobot issue #5099; torch.optim.AdamW docs.
"""
import json, math, time

import torch

_INT = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def group_of(name: str) -> str:
    if "lora_" in name:
        return "lora"
    if "lm_expert" in name:
        return "expert"
    if any(k in name for k in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp")):
        return "projections"
    return "other"


def default_schedule(every: int):
    early = {1, 2, 3, 5, 10, 20, 50}
    return lambda step: step in early or (every > 0 and step % every == 0)


class UnchangedWeightProbe:
    def __init__(self, out_path: str, every: int = 100, sample_frac: float = 0.01, seed: int = 0):
        # sample_frac: share of each tensor's elements used for the |u|/ulp quantiles (~1 M of ~104 M weights;
        # torch.quantile caps its input at 2^24)
        self.out_path, self.when, self.sample_frac = out_path, default_schedule(every), sample_frac
        self.version = 2  # v1 (c4_r1 attempt aborted 2026-11-27 17:2x): biased quantile sample, decay term always in u
        self.step = 0  # optimizer steps seen (1-based after increment)
        self.gen = torch.Generator().manual_seed(seed)
        self._idx = {}

    @staticmethod
    def _inner(opt):
        return getattr(opt, "optimizer", opt)  # accelerate's AcceleratedOptimizer wraps the torch one

    def wrap(self, optimizer):
        """Patch optimizer.step on this instance (idempotent)."""
        if getattr(optimizer, "_v3_probe", False):
            return
        orig = optimizer.step
        probe = self

        def step(*args, **kwargs):
            gs = getattr(optimizer, "gradient_state", None)
            if gs is not None and not gs.sync_gradients:
                return orig(*args, **kwargs)  # non-final micro-batch under gradient accumulation: a no-op step
            probe.step += 1
            if not probe.when(probe.step):
                return orig(*args, **kwargs)
            return probe._probe(optimizer, orig, *args, **kwargs)

        optimizer.step = step
        optimizer._v3_probe = True

    def _sample_idx(self, name, n, device):
        if name not in self._idx:
            k = max(1, math.ceil(n * self.sample_frac))  # proportional to size
            self._idx[name] = torch.randperm(n, generator=self.gen)[:k].to(device)
        return self._idx[name]

    @torch.no_grad()
    def _probe(self, optimizer, orig, *args, **kwargs):
        t0 = time.perf_counter()
        inner = self._inner(optimizer)
        if not isinstance(inner, torch.optim.AdamW):
            rec = {"step": self.step, "error": f"unsupported optimizer {type(inner).__name__}"}
            out = orig(*args, **kwargs)
            self._write(rec)
            return out
        names = getattr(self, "names", {})
        snap = []
        for gi, g in enumerate(inner.param_groups):
            for p in g["params"]:
                if not p.requires_grad:
                    continue
                snap.append((p, gi, p.detach().clone(), None if p.grad is None else p.grad.detach().clone()))
        lr_before = [g["lr"] for g in inner.param_groups]
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t1 = time.perf_counter()
        out = orig(*args, **kwargs)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t2 = time.perf_counter()
        agg = {}
        for p, gi, p0, g in snap:
            grp = inner.param_groups[gi]
            name = names.get(id(p), "?")
            key = (group_of(name), str(p.dtype).replace("torch.", ""))
            a = agg.setdefault(key, {"n": 0, "changed": 0, "no_gradient": 0, "zero_update": 0, "rounded_away": 0,
                                     "tensors": 0, "tensors_without_grad": 0, "ulp_ratio_samples": []})
            a["n"] += p.numel(); a["tensors"] += 1
            it = _INT[p.dtype]
            same = p.detach().view(it) == p0.view(it)
            a["changed"] += int((~same).sum())
            if g is None:
                a["tensors_without_grad"] += 1
                a["no_gradient"] += int(same.sum())
                continue
            st = inner.state.get(p, {})
            if "exp_avg" not in st:  # cannot rebuild the update: these unchanged elements stay unclassified
                a["tensors_without_state"] = a.get("tensors_without_state", 0) + 1
                continue
            b1, b2 = grp["betas"]; eps = grp["eps"]; wd = grp["weight_decay"]; lr = lr_before[gi]
            t = float(st["step"])
            m, v = st["exp_avg"].float(), st["exp_avg_sq"].float()
            p0f = p0.float()
            # torch AdamW (foreach) first multiplies p by (1 - lr*wd) IN THE STORAGE DTYPE; with SmolVLA's wd=1e-10
            # that factor rounds to exactly 1.0, so decay is a no-op and only the Adam term can move the weight.
            # The decay term is added only when it is representable.
            decay_effective = float(torch.tensor(1 - lr * wd, dtype=p.dtype)) != 1.0
            a["decay_effective"] = a.get("decay_effective", False) or decay_effective
            u = -(lr / (1 - b1 ** t)) * m / (v.sqrt() / math.sqrt(1 - b2 ** t) + eps)
            if decay_effective:
                u = u - lr * wd * p0f
            gz = g == 0
            a["no_gradient"] += int((same & gz).sum())
            a["zero_update"] += int((same & ~gz & (u == 0)).sum())
            a["rounded_away"] += int((same & ~gz & (u != 0)).sum())
            # |u| / ulp(p0) on a fixed subset drawn in proportion to tensor size (so the pooled quantiles estimate
            # per-element values), restricted to the population that is classified above: g != 0 and p0 != 0
            idx = self._sample_idx(name, p.numel(), p.device)
            x = p0f.reshape(-1)[idx]; uu = u.reshape(-1)[idx]; keep = (g.reshape(-1)[idx] != 0) & (x != 0)
            x, uu = x[keep], uu[keep]
            mant = {torch.bfloat16: 7, torch.float16: 10, torch.float32: 23}[p.dtype]
            ulp = torch.exp2(torch.floor(torch.log2(x.abs())) - mant)
            r = (uu.abs() / ulp)
            a["ulp_ratio_samples"].append(r[torch.isfinite(r)].cpu())
        rec = {"step": self.step, "probe_version": self.version, "lr": lr_before[0], "probe_ms": None, "optimizer_step_ms": round((t2 - t1) * 1000, 2), "groups": {}}
        for (grp, dt), a in agg.items():
            s = torch.cat(a.pop("ulp_ratio_samples")) if a["ulp_ratio_samples"] else torch.empty(0)
            unchanged = a["n"] - a["changed"]
            a.update({"dtype": dt, "unchanged": unchanged, "unchanged_frac": unchanged / max(a["n"], 1),
                      "rounded_away_frac": a["rounded_away"] / max(a["n"], 1)})
            a["ulp_ratio_n_samples"] = int(s.numel())
            if s.numel():
                q = torch.quantile(s.double(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.double))
                a["update_over_ulp_p10_p50_p90"] = [float(x) for x in q]
                a["update_below_half_ulp_frac_sample"] = float((s < 0.5).double().mean())
            rec["groups"][f"{grp}:{dt}"] = a
        rec["probe_ms"] = round((time.perf_counter() - t0) * 1000 - (t2 - t1) * 1000, 2)
        self._write(rec)
        return out

    def _write(self, rec):
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
