"""v3 · Part 1 · Config 4m: fp32 MASTER COPY with bf16 compute (storage-only arm for H4).

Config 4 changes a bundle (fp32 storage + Adam state, TF32 expert matmuls, fp32 residual stream, VLM Q/K/V
promoted to fp32 in joint attention). Config 4m changes essentially only the WEIGHT ACCUMULATOR:
  - the model keeps its bf16 action expert, so every forward/backward is the config 2 recipe
    (same dtypes, same TF32 setting, same gradient clipping on the bf16 gradients);
  - the optimizer holds an fp32 master copy of every trainable non-fp32 weight;
  - each real update: master.grad = bf16 grad (exact upcast) -> AdamW step on the master -> the bf16 model
    weight := round-to-nearest-even(master). Small updates accumulate in the master instead of being
    rounded away each step (mixed-precision master weights; Micikevicius et al., ICLR 2018);
  - the Adam moments are rounded back to bf16 values after every step (moments_bf16=True, default), so they
    are STORED as in config 2 (whose AdamW state is bf16 because the weights are). Residual difference, stated:
    within one step the update arithmetic runs in fp32, whereas config 2's foreach AdamW rounds to bf16 after
    each operation. moments_bf16=False gives classic AMP (fp32 moments).
No resume: the masters are not checkpointed (a crashed 4m run is retrained from scratch).
Cost: probe and master copy-back add time; compare 4m's time/energy with config 4 (same probe), not config 2.
Weights that are already fp32 (5 projections, 16 cross-attention k/v layers) are optimised directly, as in
config 2. Checkpoints hold the bf16 model, so evaluation and deployment are exactly config 2's path.

Install AFTER the probe wraps the optimizer, so this wrapper is outermost: it sets master gradients
before the probe snapshots them; the probe then measures the master (fp32) updates, and this module
records, on probe steps, how many bf16 model weights actually changed (JSONL `out_path`).
Skips the no-op optimizer calls on non-final micro-batches under gradient accumulation.
"""
import json, time

import torch


class MasterCopy:
    def __init__(self, out_path=None, probe=None, moments_bf16=True):
        self.out_path, self.probe, self.moments_bf16 = out_path, probe, moments_bf16
        self.pairs = []  # (bf16 model parameter, fp32 master parameter, name)
        self.steps = 0

    def install(self, optimizer, names):
        if getattr(optimizer, "_v3_master", False):
            return
        inner = getattr(optimizer, "optimizer", optimizer)
        assert isinstance(inner, torch.optim.AdamW), f"unexpected optimizer {type(inner).__name__}"
        assert not inner.state, "the master copy must be installed before the first optimizer step"
        for g in inner.param_groups:
            new = []
            for p in g["params"]:
                if p.requires_grad and p.dtype != torch.float32:
                    q = torch.nn.Parameter(p.detach().float().clone(), requires_grad=True)
                    self.pairs.append((p, q, names.get(id(p), "?")))
                    new.append(q)
                else:
                    new.append(p)
            g["params"] = new
        if self.probe is not None:
            self.probe.names.update({id(q): n + ".master" for _, q, n in self.pairs})
        orig = optimizer.step
        mc = self

        @torch.no_grad()
        def step(*args, **kwargs):
            gs = getattr(optimizer, "gradient_state", None)
            if gs is not None and not gs.sync_gradients:
                return orig(*args, **kwargs)
            mc.steps += 1
            for p, q, _ in mc.pairs:
                q.grad = None if p.grad is None else p.grad.detach().float()
            out = orig(*args, **kwargs)
            if mc.moments_bf16:  # store the Adam moments as config 2 does (bf16 values); probe already read them
                inner_ = getattr(optimizer, "optimizer", optimizer)
                for _, q, _ in mc.pairs:
                    st = inner_.state.get(q)
                    if st:
                        st["exp_avg"].copy_(st["exp_avg"].to(torch.bfloat16))
                        st["exp_avg_sq"].copy_(st["exp_avg_sq"].to(torch.bfloat16))
            record = mc.probe is not None and mc.probe.when(mc.probe.step) and mc.out_path
            changed = n = 0
            t0 = time.perf_counter()
            for p, q, _ in mc.pairs:
                if record:
                    old = p.detach().clone()
                p.data.copy_(q.data)  # fp32 -> bf16, round to nearest even
                p.grad = None         # LeRobot's zero_grad only clears what the optimizer holds (the masters)
                if record:
                    changed += int((p.detach().view(torch.int16) != old.view(torch.int16)).sum()); n += p.numel()
            if record:
                with open(mc.out_path, "a") as f:
                    f.write(json.dumps({"step": mc.steps, "probe_step": mc.probe.step, "bf16_weights": n,
                                        "bf16_changed": changed, "bf16_changed_frac": changed / max(n, 1),
                                        "copy_ms": round((time.perf_counter() - t0) * 1000, 2)}) + "\n")
            return out

        optimizer.step = step
        optimizer._v3_master = True
        return {"master_tensors": len(self.pairs), "master_numel": sum(q.numel() for _, q, _ in self.pairs)}
