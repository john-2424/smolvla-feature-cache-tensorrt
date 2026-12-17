"""v3 · Per-stage parity harness on the Orin NX (rule: no engine enters closed loop before it passes).

For each reference bundle (made on the workstation in strict FP32 PyTorch, fixed noise):
  isolated:  vision(pixels) vs img_emb; prefix(ref img_emb, tokens) vs K, V, prefix_pad;
             expert_step(ref x_t, time_emb, K, V) vs v_t for each of the 10 Euler steps
  cascaded:  vision -> prefix -> 10 x expert_step with the host Euler update vs the reference chunk
Metrics: max|diff| / rms(ref) per tensor (relative), chunk max|diff| in action-std units (actions are
normalised), non-finite counts, 48-token width asserted. Latency: CUDA events, warm-up then N runs.
Gate (pre-registered 2026-11-26): FP32 engines: stage rel < 1e-3 and chunk max < 1e-3.
  Reduced precision (FP16/INT8/mixed): chunk max < 0.05 std units AND chunk rms < 0.01 (fixed before the first
  reduced-precision verdict).
Additive options (2026-11-30; the gate code, metrics and verdict logic are unchanged):
  --stage_engines vision=DIR,prefix=DIR,expert_step=DIR  per-stage engine folders (mixed precision); a stage not
                  named there comes from --engines
  --out FILE      verdict JSON path (default unchanged: <engines>/parity_<label>.json)
  --save_chunks FILE.npz   every bundle's cascaded chunk (engine-to-engine diffs)
  per bundle also: chunk_worst_loc = Euler-integrated chunk step t, action dim, reference and engine value
"""
import argparse, glob, json, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trt_runtime import Engine, SmolVLARuntime  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--engines", default=None, help="dir with vision.plan prefix.plan expert_step.plan (trt) or *.pt2 (torch)")
ap.add_argument("--stage_engines", default="", help="vision=DIR,prefix=DIR,expert_step=DIR (overrides --engines per stage)")
ap.add_argument("--out", default=None)
ap.add_argument("--save_chunks", default=None)
ap.add_argument("--backend", default="trt", choices=["trt", "torch"])
ap.add_argument("--autocast", default="none", choices=["none", "bf16"])
ap.add_argument("--bundles", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--action_dim", type=int, default=7)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--gate", choices=["fp32", "reduced"], default="fp32")
a = ap.parse_args()
SD = dict(kv.split("=", 1) for kv in a.stage_engines.split(",") if kv)
assert set(SD) <= {"vision", "prefix", "expert_step"}, SD
assert a.engines or len(SD) == 3, "give --engines or all three --stage_engines"
assert a.engines or a.out, "without --engines, --out is required"
edir = lambda n: SD.get(n, a.engines)  # noqa: E731

class TorchStage:
    """Same call interface as Engine, backed by an exported stage program in eager PyTorch (route A)."""
    NAMES = {"vision": (["pixels"], ["img_emb"]), "prefix": (["img_emb", "lang_tokens", "lang_mask", "state"], ["K", "V", "prefix_pad"]),
             "expert_step": (["x_t", "time_emb", "K", "V", "prefix_pad"], ["v_t"])}

    def __init__(self, path, name, autocast):
        ep = torch.export.load(path)
        ex = ep.example_inputs[0] if getattr(ep, "example_inputs", None) else None
        self.dtypes = [x.dtype for x in ex] if ex is not None else None  # expected input dtypes (bf16 for native)
        self.mod = ep.module().to("cuda")
        self.ins, self.outs = self.NAMES[name]
        self.inputs = [(n, (1, 48) if n in ("lang_tokens", "lang_mask") else None, None) for n in self.ins]
        self.autocast = autocast

    def io_spec(self):
        return {"inputs": self.ins, "outputs": self.outs}

    @torch.no_grad()
    def __call__(self, feeds, sync=True):
        args = [feeds[n].to("cuda") if torch.is_tensor(feeds[n]) else torch.as_tensor(feeds[n]).to("cuda") for n in self.ins]
        if self.dtypes:
            args = [x.to(d) for x, d in zip(args, self.dtypes)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast == "bf16"):
            out = self.mod(*args)
        out = out if isinstance(out, (tuple, list)) else (out,)
        if sync:
            torch.cuda.synchronize()
        return {n: (o.float() if o.is_floating_point() else o) for n, o in zip(self.outs, out)}


if a.backend == "trt":
    E = {n: Engine(os.path.join(edir(n), f"{n}.plan")) for n in ["vision", "prefix", "expert_step"]}
else:
    E = {n: TorchStage(os.path.join(edir(n), f"{n}.pt2"), n, a.autocast) for n in ["vision", "prefix", "expert_step"]}
rt = SmolVLARuntime(E["vision"], E["prefix"], E["expert_step"])


def rel(x, y):
    x, y = x.double().cpu(), y.double().cpu()
    return float((x - y).abs().max() / (y.pow(2).mean().sqrt() + 1e-12))


def nonfinite(*ts):
    return int(sum((~torch.isfinite(t.float())).sum().item() for t in ts))


rep = {"label": a.label, "engines": a.engines, "io": {n: e.io_spec() for n, e in E.items()}, "bundles": []}
if SD:
    rep["stage_engines"] = {n: edir(n) for n in ["vision", "prefix", "expert_step"]}
CH = {}
assert E["prefix"].inputs[1][1][1] == 48, "language width must be 48"
for f in sorted(glob.glob(os.path.join(a.bundles, "bundle_*.pt"))):
    B = torch.load(f, map_location="cpu", weights_only=True)
    I = B["inputs"]
    r = {"bundle": os.path.basename(f), "task": B["task"]}
    o_v = E["vision"]({"pixels": I["pixels"]})["img_emb"].clone()
    r["iso_vision_rel"] = rel(o_v, B["img_emb"])
    o_p = {k: v.clone() for k, v in E["prefix"]({"img_emb": B["img_emb"], "lang_tokens": I["lt48"], "lang_mask": I["lm48"], "state": I["state"]}).items()}
    r["iso_prefix_K_rel"], r["iso_prefix_V_rel"] = rel(o_p["K"], B["K"]), rel(o_p["V"], B["V"])
    r["iso_prefix_pad_equal"] = bool(torch.equal(o_p["prefix_pad"].cpu(), B["prefix_pad"]))
    ex = []
    for s in B["euler"]:
        v = E["expert_step"]({"x_t": s["x_t"], "time_emb": s["time_emb"], "K": B["K"], "V": B["V"], "prefix_pad": B["prefix_pad"]})["v_t"].clone()
        ex.append(rel(v, s["v_t"]))
    r["iso_expert_rel_per_step"] = ex
    chunk = rt.chunk(I["pixels"], I["lt48"], I["lm48"], I["state"], I["noise"]).cpu()
    d = (chunk[..., :a.action_dim].double() - B["chunk"][..., :a.action_dim].double())
    r["chunk_max"] = float(d.abs().max()); r["chunk_rms"] = float(d.pow(2).mean().sqrt())
    r["chunk_vs_stock_max"] = float((chunk[..., :a.action_dim].double() - B["stock_chunk"][..., :a.action_dim].double()).abs().max())
    r["nonfinite"] = nonfinite(o_v, o_p["K"], o_p["V"], chunk)
    wi = int(d.abs().flatten().argmax()); wt, wd = divmod(wi % (d.shape[-2] * d.shape[-1]), d.shape[-1])
    r["chunk_worst_loc"] = {"t": wt, "dim": wd, "ref": float(B["chunk"][0, wt, wd]), "engine": float(chunk[0, wt, wd])}
    CH[os.path.basename(f)[:-3]] = chunk.numpy()
    rep["bundles"].append(r)
    print(json.dumps(r), flush=True)

# latency (MAXN or whatever mode is active; recorded)
B = torch.load(sorted(glob.glob(os.path.join(a.bundles, "bundle_*.pt")))[0], map_location="cpu", weights_only=True)["inputs"]
for _ in range(a.warmup):
    rt.chunk(B["pixels"], B["lt48"], B["lm48"], B["state"], B["noise"])
T = []
for _ in range(a.iters):
    t = {}
    rt.chunk(B["pixels"], B["lt48"], B["lm48"], B["state"], B["noise"], timing=t)
    T.append(t)
med = lambda k: sorted(x[k] for x in T)[len(T) // 2]
rep["latency_ms_median"] = {k: round(med(k), 3) for k in T[0]}
rep["power_mode"] = os.popen("nvpmodel -q 2>/dev/null | head -1").read().strip()
W = rep["bundles"]
stage_worst = max(max(b["iso_vision_rel"], b["iso_prefix_K_rel"], b["iso_prefix_V_rel"], max(b["iso_expert_rel_per_step"])) for b in W)
chunk_worst = max(b["chunk_max"] for b in W); rms_worst = max(b["chunk_rms"] for b in W)
if a.gate == "fp32":
    ok = stage_worst < 1e-3 and chunk_worst < 1e-3
else:
    ok = chunk_worst < 0.05 and rms_worst < 0.01
rep["verdict"] = {"gate": a.gate, "stage_rel_worst": stage_worst, "chunk_max_worst": chunk_worst, "chunk_rms_worst": rms_worst,
                  "nonfinite": sum(b["nonfinite"] for b in W), "pad_equal": all(b["iso_prefix_pad_equal"] for b in W),
                  "pass": bool(ok and all(b["iso_prefix_pad_equal"] for b in W) and sum(b["nonfinite"] for b in W) == 0)}
out = a.out or os.path.join(a.engines, f"parity_{a.label}.json")
if a.save_chunks:
    import numpy as np
    np.savez(a.save_chunks, **CH)
json.dump(rep, open(out, "w"), indent=1)
print(json.dumps({"latency_ms_median": rep["latency_ms_median"], "power_mode": rep["power_mode"], **rep["verdict"]}))
