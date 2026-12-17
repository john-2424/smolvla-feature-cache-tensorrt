"""v3 · Part 1 · Config 3 CPU unit test of cache/layer_cache.py (runs without a GPU: CUDA_VISIBLE_DEVICES="").

What: builds the layer cache for the first N frames of LIBERO-Object with LeRobot's own factories and preprocessing
(make_policy from smolvla_base; make_pre_post_processors with the overrides lerobot_train.py 676-714 applies;
resolve_delta_timestamps for the 50-step action chunk; lerobot_train._preprocess_dataset_batch), reads one batch
through KVDataset (the DataLoader-worker read path) and runs layer_cache.equivalence_report: loss and every
trainable gradient cached vs uncached with fixed noise/time, the noise floors (repeat; per-sample uncached forward),
and the cached K/V vs the K/V the uncached training forward computes. Also checks: the 'main' read mode gives the
same loss as the worker mode, and a tampered language token is rejected. Added by the review fixes (2026-11-30):
the limited build has the full dataset's language slots S (max over all tasks); KVDataset.__getitems__ (LeRobot's
batched path) returns the same items and rows as __getitem__; cold and warm reads (and a pickled reader, as in the
spawned workers) return the same rows; a lang_slots="max_length" cache (3.6 MB/frame) holds bit-for-bit the same
valid K/V with zeros in the pad slots, and _fit gives bit-identical forward inputs from both layouts, so the two
layouts give the same loss and gradients by construction.
Why on CPU: GPU 1 is busy; the GPU equivalence smoke (train_config3.sh with V3_EQUIV_TEST=1) is the real gate.
On CPU the bf16 noise floor can be ~0 (deterministic kernels), so the exit test also accepts rel L2 < 1e-2.
Usage: CUDA_VISIBLE_DEVICES="" nice -n 19 python -I test_layer_cache.py --out <dir> [--frames 32] [--batch 8]
"""
import argparse, json, os, sys, time

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--frames", type=int, default=32)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(args.threads)
assert not torch.cuda.is_available(), "CPU test: run with CUDA_VISIBLE_DEVICES=''"

from huggingface_hub import snapshot_download  # noqa: E402
import lerobot.scripts.lerobot_train as T  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402
from torch.utils.data._utils.collate import default_collate  # noqa: E402

import layer_cache as LC  # noqa: E402
from vision_cache import camera_order  # noqa: E402

REPO, REV = "lerobot/libero_object_image", "e1e080d7df1d0a359dff5c86c222e047549f447f"
RENAME = {"observation.images.image": "observation.images.camera1", "observation.images.wrist_image": "observation.images.camera2"}
t_all = time.time()
BASE = snapshot_download("lerobot/smolvla_base", revision="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6", local_files_only=True)
ROOT = snapshot_download(REPO, repo_type="dataset", revision=REV, local_files_only=True)
os.makedirs(args.out, exist_ok=True)
cdir = os.path.join(args.out, "cache")
assert not os.path.exists(os.path.join(cdir, "meta.json")), f"{cdir} exists; use a fresh --out"

# policy exactly as lerobot-train builds it from --policy.path (cfg.pretrained_path), on the CPU
cfg = PreTrainedConfig.from_pretrained(BASE)
cfg.pretrained_path = BASE
cfg.device = "cpu"
meta = LeRobotDatasetMetadata(REPO, root=ROOT, revision=REV)
policy = make_policy(cfg=cfg, ds_meta=meta, rename_map=RENAME)
# processors with the overrides lerobot_train.py applies for a pretrained policy (676-714), device = cpu
stats = T.rename_stats(meta.stats, RENAME)
pre, _ = make_pre_post_processors(
    policy_cfg=cfg, pretrained_path=BASE, pretrained_revision=cfg.pretrained_revision, dataset_stats=stats,
    preprocessor_overrides={"device_processor": {"device": "cpu"},
                            "normalizer_processor": {"features": {**policy.config.input_features, **policy.config.output_features},
                                                     "norm_map": policy.config.normalization_mapping, "stats": stats},
                            "rename_observations_processor": {"rename_map": RENAME}},
    postprocessor_overrides={"unnormalizer_processor": {"features": policy.config.output_features,
                                                        "norm_map": policy.config.normalization_mapping, "stats": stats}})
ds_build = LeRobotDataset(REPO, root=ROOT, revision=REV)
ds_train = LeRobotDataset(REPO, root=ROOT, revision=REV, delta_timestamps=resolve_delta_timestamps(cfg, meta, RENAME))
cams = camera_order(policy, RENAME, set(meta.camera_keys))


def prep(b):
    return T._preprocess_dataset_batch(b, meta.camera_keys, RENAME, pre)


t0 = time.time()
bmeta = LC.build_layer_cache(policy, ds_build, prep, cams, cdir, batch_size=8, num_workers=2, limit=args.frames)
build_s = time.time() - t0
cache = LC.LayerCache(cdir)
spot = LC.spot_check(policy, ds_build, prep, cache, rows=[0, args.frames // 2, args.frames - 1])
switch = LC.install_layer_cache(policy, cache, cams)
policy.train()  # as lerobot_train does before the loop; the VLM stays in eval (smolvlm_with_expert.py 197-204)

# one batch through the worker read path (KVDataset), then the training preprocessing with the K/V held aside
kvds = LC.KVDataset(ds_train, cdir)
rows = np.random.default_rng(0).choice(args.frames, size=args.batch, replace=False).tolist()
batch = default_collate([kvds[i] for i in rows])
kv = batch.pop(LC.KV_KEY)
batch = prep(batch)
batch[LC.KV_KEY] = kv.view(torch.bfloat16)
t0 = time.time()
rep = LC.equivalence_report(policy, batch, switch, cache)
equiv_s = time.time() - t0

# main read mode (no KV_KEY in the batch -> synchronous read in forward) must give the worker-mode cached loss
torch.manual_seed(0)
a = batch["action"]
noise = torch.randn(a.shape[0], policy.config.chunk_size, policy.config.max_action_dim)
tm = torch.rand(a.shape[0]) * 0.999 + 0.001
with torch.no_grad():
    l_worker = float(policy.forward(dict(batch), noise=noise.clone(), time=tm.clone())[0])
    l_main = float(policy.forward({k: v for k, v in batch.items() if k != LC.KV_KEY}, noise=noise.clone(), time=tm.clone())[0])
# a stale cache (different task tokens) must be rejected
bad = dict(batch)
bad["observation.language.tokens"] = batch["observation.language.tokens"].clone()
bad["observation.language.tokens"][0, 0] += 1
try:
    with torch.no_grad():
        policy.forward(bad, noise=noise.clone(), time=tm.clone())
    stale_rejected = False
except RuntimeError:
    stale_rejected = True

# S over ALL tasks of the dataset (the limited build must have the full build's layout)
ti = np.asarray(ds_build.hf_dataset["task_index"])
firsts = [int(np.argmax(ti == t)) for t in np.unique(ti)]
lm_all = prep(default_collate([ds_build[i] for i in firsts]))["observation.language.attention_mask"]
s_expected = int(lm_all.sum(1).max())
s_ok = bmeta["lang_slots"] == s_expected and len(np.unique(ti[:args.frames])) < len(firsts)

# __getitems__ (LeRobot's batched Arrow gather, used by PyTorch's fetcher) == per-item __getitem__, rows included
import pickle  # noqa: E402
import torch.utils.data._utils.fetch as fetch_mod  # noqa: E402
gi = kvds.__getitems__(rows)
pi = [kvds[i] for i in rows]
same = all(set(a_.keys()) == set(b_.keys()) and all(
    (torch.equal(a_[k], b_[k]) if torch.is_tensor(a_[k]) else a_[k] == b_[k]) for k in a_) for a_, b_ in zip(gi, pi))
fetcher_uses = hasattr(kvds, "__getitems__") and bool(kvds.__getitems__) and "__getitems__" in open(fetch_mod.__file__).read()
# cold (default) vs warm reads, and a pickled reader (what a spawned worker gets)
warm = LC.KVDataset(ds_train, cdir, cold=False)
r2 = pickle.loads(pickle.dumps(kvds.reader))
reads_ok = all(torch.equal(kvds.reader.row(r), warm.reader.row(r)) and torch.equal(kvds.reader.row(r), r2.row(r)) for r in rows)
getitems = {"items_identical": bool(same), "fetcher_has_getitems_path": bool(fetcher_uses), "cold_warm_pickled_rows_identical": bool(reads_ok),
            "pickled_cold_flag": r2.cold, "inner_type_has_getitems": hasattr(type(ds_train), "__getitems__")}

# lang_slots="max_length" (3.6 MB/frame, the pre-registered layout): same valid K/V, zero pads, identical forward input
nmax = 8
cdir_max = os.path.join(args.out, "cache_max")
# (the installed stand-ins are inactive outside a cached forward, st["kv"] is None, so the build runs LeRobot's prefill)
mmeta = LC.build_layer_cache(policy, ds_build, prep, cams, cdir_max, batch_size=8, num_workers=2, limit=nmax, lang_slots="max_length")
cmax = LC.LayerCache(cdir_max)
idx = torch.arange(nmax)
kv_v, kv_m = cache.read(idx), cmax.read(idx)
Tv, Tm = kv_v.shape[3], kv_m.shape[3]
P = cache.meta["n_img_tokens"] + cache.meta["lang_max_length"]
maxlen = {"bytes_per_frame": mmeta["bytes_per_frame"], "lang_slots": mmeta["lang_slots"], "T_valid_layout": Tv, "T_max_layout": Tm,
          "valid_part_bit_identical": bool(torch.equal(kv_m[:, :, :, :Tv], kv_v)),
          "extra_slots_all_zero": bool((kv_m[:, :, :, Tv:] == 0).all()),
          "fit_bit_identical": bool(torch.equal(LC._fit(kv_v.view(torch.bfloat16), P).view(torch.int16), LC._fit(kv_m.view(torch.bfloat16), P).view(torch.int16))),
          "tokens_identical": bool(np.array_equal(cmax.tokens[:, :cache.S], cache.tokens[:nmax]))}
try:
    cmax.check_tokens(idx, *[prep(default_collate([ds_build[i] for i in range(nmax)]))[k] for k in
                             ("observation.language.tokens", "observation.language.attention_mask")])
    maxlen["check_tokens_ok"] = True
except RuntimeError:
    maxlen["check_tokens_ok"] = False
maxlen["pass"] = bool(mmeta["lang_slots"] == cache.meta["lang_max_length"] and Tm == P and maxlen["valid_part_bit_identical"]
                      and maxlen["extra_slots_all_zero"] and maxlen["fit_bit_identical"] and maxlen["tokens_identical"] and maxlen["check_tokens_ok"])

v = rep["verdict"]
res = {"frames": args.frames, "batch_rows": rows, "threads": args.threads, "build_s": round(build_s, 1), "equiv_s": round(equiv_s, 1),
       "total_s": round(time.time() - t_all, 1), "build_meta": bmeta, "spot_check": spot,
       "main_vs_worker_loss": {"worker": l_worker, "main": l_main, "identical": l_worker == l_main},
       "stale_tokens_rejected": stale_rejected, "lang_slots_full_dataset": {"S": bmeta["lang_slots"], "expected": s_expected, "ok": s_ok},
       "getitems_and_reads": getitems, "max_length_layout": maxlen,
       "switch_counters": {k: switch[k] for k in ("calls", "read_s", "h2d_s", "tok_s", "mode")}, "report": rep}
res["pass"] = bool((v["within_2x_noise_floor"] or v["within_bf16_abs_tol_1e-2"]) and rep["worker_rows_match"]
                   and l_worker == l_main and stale_rejected and v["kv_worst_rel_l2"] < 2e-2
                   and s_ok and all(getitems[k] for k in ("items_identical", "fetcher_has_getitems_path", "cold_warm_pickled_rows_identical"))
                   and getitems["pickled_cold_flag"] and maxlen["pass"])
json.dump(res, open(os.path.join(args.out, "test_layer_cache.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("pass", "build_s", "equiv_s", "total_s", "spot_check", "main_vs_worker_loss", "stale_tokens_rejected")}))
print(json.dumps({k: rep[k] for k in ("losses", "seconds_fwd_bwd", "cached_vs_uncached", "cached_repeat", "noise_floor_repeat",
                                      "noise_floor_per_sample", "verdict", "worker_rows_match")}))
print(json.dumps({k: vv for k, vv in rep["kv_vs_uncached_forward"].items() if k != "per_layer"}))
sys.exit(0 if res["pass"] else 1)
