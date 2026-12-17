"""v3 · Make a fine-tuned checkpoint's declared input features match what it was actually trained on.

Why: fine-tuning from lerobot/smolvla_base keeps the base's declared input features in config.json
(state (6,), cameras camera1-3) although training used the dataset's features after rename
(state (8,), camera1 + camera2). LeRobot's evaluator then refuses the checkpoint ("Checkpoint feature
shape mismatch for observation.state: expected (6,), got (8,)"). The weights are unaffected: state is
zero-padded to max_state_dim=32 before state_proj either way, and a camera missing from the batch is
skipped when empty_cameras == 0, which is exactly what happened in training.
What it does: rewrites config.json of the COPY used for evaluation (original kept as config.orig.json):
observation.state shape := dataset state shape; visual features := the renamed dataset cameras only.
Usage: python -I fix_ckpt_features.py <pretrained_model_dir> <dataset_info.json>
"""
import json, os, shutil, sys

d, info_path = sys.argv[1], sys.argv[2]
cfg_p, tc_p = os.path.join(d, "config.json"), os.path.join(d, "train_config.json")
if not os.path.exists(os.path.join(d, "config.orig.json")):
    shutil.copy(cfg_p, os.path.join(d, "config.orig.json"))
cfg = json.load(open(os.path.join(d, "config.orig.json")))
rename = json.load(open(tc_p)).get("rename_map", {})
feats = json.load(open(info_path))["features"]
new_in = {}
for k, v in feats.items():
    if v["dtype"] in ("image", "video"):
        name = rename.get(k, k)
        h, w, c = v["shape"]
        new_in[name] = {"type": "VISUAL", "shape": [c, h, w]}
    elif k == "observation.state":
        new_in[k] = {"type": "STATE", "shape": list(v["shape"])}
assert "observation.state" in new_in and any(x["type"] == "VISUAL" for x in new_in.values())
assert cfg.get("empty_cameras", 0) == 0
cfg["input_features"] = new_in
json.dump(cfg, open(cfg_p, "w"), indent=4)
print("fixed", d, {k: v["shape"] for k, v in new_in.items()})
