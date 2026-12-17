"""v3 · Export the three SmolVLA stages to ONNX (FP32, static batch 1 / 2 cameras / 48 tokens) and
check them in ONNX Runtime (CPU) against the PyTorch stages and against LeRobot's sample_actions.

Also saves torch.export ExportedPrograms (.pt2) of each stage for the NX PyTorch baseline (route A),
and a reference bundle (inputs, per-stage outputs, all 10 Euler steps) per frame for later parity
checks on TensorRT.

Usage: python export_onnx.py --tag smolvla_libero [--ckpt_dir DIR] --frames 4 --opset 18
Pass rule (pre-registered): per stage, max|ORT-PyTorch| / rms(PyTorch) < 1e-4; full chunk vs stock
sample_actions max |diff| < 1e-4 action-std units.
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smolvla_stages import ExpertStepStage, PrefixStage, VisionStage, apply_precision, euler_times, run_stages, time_embedding  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--ckpt_repo", default="lerobot/smolvla_libero")
ap.add_argument("--ckpt_rev", default="a24f1f380461b665158d52acd140152c79e8b36d")
ap.add_argument("--ckpt_dir", default=None)
ap.add_argument("--data_repo", default="lerobot/libero")
ap.add_argument("--data_rev", default="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
ap.add_argument("--cams", default="observation.images.image,observation.images.image2")
ap.add_argument("--frames", type=int, default=4)
ap.add_argument("--opset", type=int, default=18)
ap.add_argument("--dynamo", type=int, default=1)
ap.add_argument("--out", default=os.path.expanduser("~/msd_v3/export"))
ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "fp16i", "native"])
ap.add_argument("--skip_ort", action="store_true")
ap.add_argument("--device", default="cpu")
ap.add_argument("--skip_pt2", action="store_true")
a = ap.parse_args()
torch.manual_seed(0)
OUT = os.path.join(a.out, a.tag)
os.makedirs(OUT, exist_ok=True)

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

ckpt = a.ckpt_dir or snapshot_download(a.ckpt_repo, revision=a.ckpt_rev, local_files_only=True)
policy = apply_precision(SmolVLAPolicy.from_pretrained(ckpt).to("cpu").eval(), a.precision).to(a.device)
pre, _ = make_pre_post_processors(policy.config, pretrained_path=ckpt)
tok = policy.model.vlm_with_expert.processor.tokenizer
stages = {"vision": VisionStage(policy).eval(), "prefix": PrefixStage(policy).eval(), "expert_step": ExpertStepStage(policy).eval()}
root = snapshot_download(a.data_repo, repo_type="dataset", revision=a.data_rev, local_files_only=True)
ds = LeRobotDataset(a.data_repo, root=root, revision=a.data_rev)
cam1, cam2 = a.cams.split(",")
rng = np.random.default_rng(1)
idxs = sorted(rng.choice(len(ds), size=a.frames, replace=False).tolist())
L = policy.config.tokenizer_max_length


def make_inputs(idx):
    item = ds[idx]
    obs = {"observation.images.camera1": item[cam1], "observation.images.camera2": item[cam2],
           "observation.state": item["observation.state"], "task": item["task"]}
    b = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in pre(obs).items()}
    images, img_masks = policy.prepare_images(b)
    state = policy.prepare_state(b)
    enc = tok([item["task"] + "\n"], padding="max_length", max_length=L, truncation=True, return_tensors="pt", padding_side="right")
    pixels = torch.cat([b["observation.images.camera1"], b["observation.images.camera2"]], 0).float()
    noise = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, generator=torch.Generator().manual_seed(idx))
    return dict(item_task=item["task"], images=images, img_masks=img_masks, lt=b["observation.language.tokens"],
                lm=b["observation.language.attention_mask"], state=state, pixels=pixels,
                lt48=enc["input_ids"].to(a.device), lm48=enc["attention_mask"].bool().to(a.device), noise=noise.to(a.device))


# ---- export with the first frame as the example ----
ex = make_inputs(idxs[0])
with torch.no_grad():
    img_emb = stages["vision"](ex["pixels"])
    K, V, pad = stages["prefix"](img_emb, ex["lt48"], ex["lm48"], ex["state"])
    te = time_embedding(policy, 1.0, device=a.device)
spec = {
    "vision": ((ex["pixels"],), ["pixels"], ["img_emb"]),
    "prefix": ((img_emb, ex["lt48"], ex["lm48"], ex["state"]), ["img_emb", "lang_tokens", "lang_mask", "state"], ["K", "V", "prefix_pad"]),
    "expert_step": ((ex["noise"], te, K, V, pad), ["x_t", "time_emb", "K", "V", "prefix_pad"], ["v_t"]),
}
meta = {"tag": a.tag, "precision": a.precision, "ckpt": ckpt, "opset": a.opset, "dynamo": bool(a.dynamo), "torch": torch.__version__, "onnx": onnx.__version__,
        "ort": ort.__version__, "shapes": {}, "export_sec": {}}
for name, (args_, inames, onames) in spec.items():
    path = os.path.join(OUT, f"{name}.onnx")
    t0 = time.time()
    with torch.no_grad():
        if a.dynamo:
            prog = torch.onnx.export(stages[name], args_, dynamo=True, opset_version=a.opset, input_names=inames, output_names=onames,
                                     external_data=True, optimize=True)
            prog.save(path, external_data=True)
        else:
            torch.onnx.export(stages[name], args_, path, opset_version=a.opset, input_names=inames, output_names=onames, dynamo=False)
    meta["export_sec"][name] = round(time.time() - t0, 1)
    meta["shapes"][name] = {n: list(t.shape) for n, t in zip(inames, args_)}
    if a.skip_pt2:
        print(f"exported {name} in {meta['export_sec'][name]} s", flush=True)
        continue
    try:  # ExportedProgram for the NX PyTorch baseline (route A)
        ep = torch.export.export(stages[name], args_)
        torch.export.save(ep, os.path.join(OUT, f"{name}.pt2"))
    except Exception as e:  # recorded, not fatal
        meta.setdefault("pt2_errors", {})[name] = repr(e)[:400]
    print(f"exported {name} in {meta['export_sec'][name]} s", flush=True)

if a.skip_ort:
    json.dump({"meta": meta}, open(os.path.join(OUT, "export_meta.json"), "w"), indent=1)
    print("skip ORT parity"); sys.exit(0)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
sess = {n: ort.InferenceSession(os.path.join(OUT, f"{n}.onnx"), so, providers=["CPUExecutionProvider"]) for n in spec}


def ort_run(name, feeds):
    s = sess[name]
    return s.run(None, {i.name: (feeds[i.name].numpy() if torch.is_tensor(feeds[i.name]) else feeds[i.name]) for i in s.get_inputs()})


def rel(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if y.dtype == bool or y.size == 0:
        return 0.0
    return float(np.abs(x - y).max() / (np.sqrt((y**2).mean()) + 1e-12))


report = {"meta": meta, "frames": []}
bdir = os.path.join(OUT, "bundles"); os.makedirs(bdir, exist_ok=True)
ad = policy.config.action_feature.shape[0]
for idx in idxs:
    x = make_inputs(idx)
    with torch.no_grad():
        stock = policy.model.sample_actions(x["images"], x["img_masks"], x["lt"], x["lm"], x["state"], noise=x["noise"].clone())
        rec = []
        ours, inter = run_stages(policy, *stages.values(), x["pixels"], x["lt48"], x["lm48"], x["state"], x["noise"].clone(), record=rec)
    # isolated per-stage ORT checks
    o_v = ort_run("vision", {"pixels": x["pixels"]})[0]
    o_p = ort_run("prefix", {"img_emb": inter["img_emb"], "lang_tokens": x["lt48"], "lang_mask": x["lm48"], "state": x["state"]})
    iso_e = [rel(ort_run("expert_step", {"x_t": r["x_t"], "time_emb": r["time_emb"], "K": inter["K"], "V": inter["V"], "prefix_pad": inter["prefix_pad"]})[0], r["v_t"]) for r in rec]
    # cascaded ORT run of the whole chunk
    ce = ort_run("vision", {"pixels": x["pixels"]})[0]
    cK, cV, cpad = ort_run("prefix", {"img_emb": ce, "lang_tokens": x["lt48"], "lang_mask": x["lm48"], "state": x["state"]})
    times, dt = euler_times(policy.config.num_steps)
    xt = x["noise"].numpy().copy()
    for t in times:
        v = ort_run("expert_step", {"x_t": xt, "time_emb": time_embedding(policy, t).numpy(), "K": cK, "V": cV, "prefix_pad": cpad})[0]
        xt = xt + dt * v
    fr = {"index": idx, "task": x["item_task"],
          "iso_vision_rel": rel(o_v, inter["img_emb"]), "iso_prefix_K_rel": rel(o_p[0], inter["K"]), "iso_prefix_V_rel": rel(o_p[1], inter["V"]),
          "iso_prefix_pad_equal": bool(np.array_equal(o_p[2], inter["prefix_pad"].numpy())), "iso_expert_rel_max": max(iso_e),
          "chunk_ours_vs_stock_max": float((ours[..., :ad] - stock[..., :ad]).abs().max()),
          "chunk_ort_vs_stock_max": float(np.abs(xt[..., :ad] - stock[..., :ad].numpy()).max()),
          "chunk_ort_vs_stock_rms": float(np.sqrt(((xt[..., :ad] - stock[..., :ad].numpy()) ** 2).mean()))}
    report["frames"].append(fr)
    print(json.dumps(fr), flush=True)
    torch.save({"inputs": {k: x[k] for k in ["pixels", "lt48", "lm48", "state", "noise"]}, "task": x["item_task"],
                "img_emb": inter["img_emb"], "K": inter["K"], "V": inter["V"], "prefix_pad": inter["prefix_pad"],
                "euler": rec, "chunk": ours, "stock_chunk": stock}, os.path.join(bdir, f"bundle_{idx}.pt"))
F = report["frames"]
report["verdict"] = {"worst_stage_rel": max(max(f["iso_vision_rel"], f["iso_prefix_K_rel"], f["iso_prefix_V_rel"], f["iso_expert_rel_max"]) for f in F),
                     "worst_chunk_ort_vs_stock": max(f["chunk_ort_vs_stock_max"] for f in F),
                     "pad_equal": all(f["iso_prefix_pad_equal"] for f in F)}
report["verdict"]["pass"] = bool(report["verdict"]["worst_stage_rel"] < 1e-4 and report["verdict"]["worst_chunk_ort_vs_stock"] < 1e-4 and report["verdict"]["pad_equal"])
json.dump(report, open(os.path.join(OUT, "onnx_parity.json"), "w"), indent=1)
print(json.dumps(report["verdict"]))
