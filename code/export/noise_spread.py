"""v3 · How different are two action chunks that the SAME FP32 policy produces for the SAME observation,
when only the flow-matching noise differs? This is the yardstick for engine deviations: an engine whose
error is far below the policy's own sampling spread cannot be distinguished from a different noise draw.

For each reference bundle: run the strict-FP32 stages with K noise seeds; report pairwise max|diff| and
rms in action-std units over the full 50-step chunk and over the first 10 actions (the ones executed,
n_action_steps=10).
"""
import argparse, glob, itertools, json, os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smolvla_stages import ExpertStepStage, PrefixStage, VisionStage, run_stages  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bundles", required=True)
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--action_dim", type=int, default=7)
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt_dir", default=None)  # 2026-11-29: our own checkpoints (default = the published one, unchanged)
a = ap.parse_args()
torch.set_num_threads(8)
from huggingface_hub import snapshot_download  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

ckpt = a.ckpt_dir or snapshot_download("lerobot/smolvla_libero", revision="a24f1f380461b665158d52acd140152c79e8b36d")
policy = SmolVLAPolicy.from_pretrained(ckpt).to("cpu").eval().float()
V, P, E = VisionStage(policy).eval(), PrefixStage(policy).eval(), ExpertStepStage(policy).eval()
rep = {"ckpt": ckpt, "bundles": []}
for f in sorted(glob.glob(os.path.join(a.bundles, "bundle_*.pt"))):
    B = torch.load(f, map_location="cpu", weights_only=True)["inputs"]
    chunks = []
    for s in range(a.seeds):
        nz = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(1000 + s))
        x, _ = run_stages(policy, V, P, E, B["pixels"], B["lt48"], B["lm48"], B["state"], nz)
        chunks.append(x[..., : a.action_dim].double())
    pairs = []
    for i, j in itertools.combinations(range(a.seeds), 2):
        d = chunks[i] - chunks[j]
        pairs.append({"max": float(d.abs().max()), "rms": float(d.pow(2).mean().sqrt()),
                      "max_first10": float(d[:, :10].abs().max()), "rms_first10": float(d[:, :10].pow(2).mean().sqrt())})
    agg = {k: {"min": min(p[k] for p in pairs), "median": sorted(p[k] for p in pairs)[len(pairs) // 2], "max": max(p[k] for p in pairs)} for k in pairs[0]}
    rep["bundles"].append({"bundle": os.path.basename(f), "pairs": len(pairs), **agg})
    print(json.dumps(rep["bundles"][-1]), flush=True)
json.dump(rep, open(a.out, "w"), indent=1)
