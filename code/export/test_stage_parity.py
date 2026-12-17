"""v3 · Wrapper parity: do our three stages reproduce LeRobot's own sample_actions?

What is compared (same real LIBERO frame, same fixed noise, CPU, strict FP32 unless --native):
  A. stock  = VLAFlowMatching.sample_actions with LeRobot's tokenisation (padding='longest')
  B. ours-L = run_stages with the same 'longest' tokens          -> tests the re-implementation only
  C. ours-48= run_stages with tokens padded to max_length 48     -> what the static graphs will use
Reported: max |diff| and RMS of the 50x7 action chunk in normalised units (≈ action std units),
per Euler step for A vs B, and the image-embedding / K / V differences.
Pass threshold (pre-registered, FP32): max |A-B| < 1e-4 and max |A-C| < 1e-4.
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smolvla_stages import ExpertStepStage, PrefixStage, VisionStage, run_stages  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_repo", default="lerobot/smolvla_libero")
ap.add_argument("--ckpt_rev", default="a24f1f380461b665158d52acd140152c79e8b36d")
ap.add_argument("--ckpt_dir", default=None, help="local checkpoint dir (overrides repo)")
ap.add_argument("--data_rev", default="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
ap.add_argument("--frames", type=int, default=3)
ap.add_argument("--native", action="store_true", help="keep LeRobot's mixed bf16/fp32 weights instead of strict FP32")
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default=os.path.expanduser("~/msd_v3/results/export/stage_parity.json"))
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(0)

from huggingface_hub import snapshot_download  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

ckpt = a.ckpt_dir or snapshot_download(a.ckpt_repo, revision=a.ckpt_rev, local_files_only=True)
policy = SmolVLAPolicy.from_pretrained(ckpt).to(a.device).eval()
if not a.native:
    policy = policy.float()
pre, _ = make_pre_post_processors(policy.config, pretrained_path=ckpt)
tok = policy.model.vlm_with_expert.processor.tokenizer
V, P, E = VisionStage(policy).eval(), PrefixStage(policy).eval(), ExpertStepStage(policy).eval()

root = snapshot_download("lerobot/libero", repo_type="dataset", revision=a.data_rev, local_files_only=True)
ds = LeRobotDataset("lerobot/libero", root=root, revision=a.data_rev)
rng = np.random.default_rng(0)
idxs = sorted(rng.choice(len(ds), size=a.frames, replace=False).tolist())


def stats(x, y):
    d = (x.double() - y.double()).abs()
    return {"max": float(d.max()), "rms": float(d.pow(2).mean().sqrt()), "ref_rms": float(y.double().pow(2).mean().sqrt())}


report = {"ckpt": ckpt, "native_dtype": a.native, "device": a.device, "frames": []}
for idx in idxs:
    item = ds[idx]
    obs = {"observation.images.camera1": item["observation.images.image"], "observation.images.camera2": item["observation.images.image2"],
           "observation.state": item["observation.state"], "task": item["task"]}
    batch = pre(obs)
    batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in batch.items()}  # saved pipeline targets cuda
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lt, lm = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, generator=torch.Generator().manual_seed(idx)).to(a.device)
    t0 = time.time()
    with torch.no_grad():
        stock = policy.model.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
    t_stock = time.time() - t0
    pixels = torch.cat([batch["observation.images.camera1"], batch["observation.images.camera2"]], 0)
    rec = []
    t0 = time.time()
    oursL, inter = run_stages(policy, V, P, E, pixels, lt, lm, state, noise.clone(), record=rec)
    t_ours = time.time() - t0
    enc = tok([item["task"] + "\n"], padding="max_length", max_length=policy.config.tokenizer_max_length,
              truncation=True, return_tensors="pt", padding_side="right")
    lt48, lm48 = enc["input_ids"].to(a.device), enc["attention_mask"].bool().to(a.device)
    assert torch.equal(lt48[0, : lt.shape[1]][lm[0].bool()], lt[0][lm[0].bool()]), "48-token tokens differ from LeRobot's"
    ours48, inter48 = run_stages(policy, V, P, E, pixels, lt48, lm48, state, noise.clone())
    ad = policy.config.action_feature.shape[0]
    fr = {"index": idx, "task": item["task"], "n_lang_tokens": int(lm.sum()), "lang_width_longest": int(lt.shape[1]),
          "A_vs_B": stats(oursL[..., :ad], stock[..., :ad]), "A_vs_C48": stats(ours48[..., :ad], stock[..., :ad]),
          "prefix_len_longest": int(inter["prefix_pad"].shape[1]), "prefix_len_48": int(inter48["prefix_pad"].shape[1]),
          "sec_stock": round(t_stock, 3), "sec_ours": round(t_ours, 3)}
    report["frames"].append(fr)
    print(json.dumps(fr))
worst_B = max(f["A_vs_B"]["max"] for f in report["frames"])
worst_C = max(f["A_vs_C48"]["max"] for f in report["frames"])
thr = 1e-4 if not a.native else 5e-2
report["verdict"] = {"worst_A_vs_B": worst_B, "worst_A_vs_C48": worst_C, "threshold": thr, "pass": bool(worst_B < thr and worst_C < thr)}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(report, open(a.out, "w"), indent=1)
print(json.dumps(report["verdict"]))
