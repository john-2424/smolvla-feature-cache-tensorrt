"""v3 · Part 1 launcher: LeRobot's own `lerobot-train`, unchanged, plus the vision cache (config 2).

Everything (dataset, dataloader, preprocessor, optimizer, scheduler, logging, checkpoints) is LeRobot's
code path; we only wrap `make_policy` (build or load the cache inside the job, on the training GPU,
then install it) and optionally `update_policy` (equivalence test on the first real batch).

Environment variables:
  V3_CACHE_DIR      cache directory (built if emb.npy is missing)          [required]
  V3_DATA_REPO / V3_DATA_ROOT / V3_DATA_REV   the training dataset (same as --dataset.*)  [required]
  V3_RENAME         JSON rename map (same as --rename_map)                 [required]
  V3_EQUIV_TEST=1   run the cached-vs-uncached gradient test on the first batch, write JSON, exit
  V3_EQUIV_OUT      where to write the equivalence report
  --- added 2026-11-27 for configs 4 and 6 (all off by default, so configs 1/2 are unchanged) ---
  V3_TRAINABLE_FP32=1   hand cast: every trainable weight (the action expert, 96.6 M of them bf16 by
                        default) is cast to float32 before the optimizer is built (the effect of LeRobot PR
                        #5111; `--policy.dtype` is ignored upstream). What changes vs config 2 is a BUNDLE:
                        fp32 storage and Adam state; expert matmuls in TF32 (LeRobot's default tf32=True);
                        an fp32 residual stream in the expert; and, in the joint self-attention layers, the
                        frozen VLM's own Q/K/V promoted to fp32 by the concatenation with the expert's. Not storage alone.
  V3_EXPECT_TRAINABLE_DTYPE=float32   abort at the first step unless every trainable weight has this dtype
  V3_CENSUS_OUT     JSON with the trainable-weight census (names, counts, dtypes) at the first step
  V3_PROBE_EVERY=N  unchanged-weight probe (#5099 three-way split) every N optimizer steps (+ steps
                    1,2,3,5,10,20,50); V3_PROBE_OUT = its JSONL file
  V3_MASTER_FP32=1  config 4m (2026-11-28): bf16 model/compute as config 2, fp32 master copy + fp32 Adam state
                    in the optimizer (master_copy.py); V3_MASTER_OUT = JSONL of bf16 weights changed per probe
  V3_ROUNDTRIP=1    test runs only: after each checkpoint save, reload it the way lerobot-eval does and
                    compare losses on the first batch with fixed noise/time; V3_ROUNDTRIP_OUT = JSONL
                    (with V3_ALL_FP32=1, added 2026-11-30: also loss_reloaded_all_fp32 = the loaded policy after
                    .float() + bit-exact reload of model.safetensors, as eval/eval_fp32_expert.py V3_EVAL_ALL_FP32=1)
  --- added 2026-11-30 for config 7 (all off by default, so configs 1-6 are unchanged) ---
  V3_NO_CACHE=1     no vision cache (config 7 trains the vision encoder, so a cache would be stale); V3_CACHE_DIR
                    is then ignored and the policy is LeRobot's, untouched apart from the casts below
  V3_ALL_FP32=1     the WHOLE policy (vision, language, expert, projections, buffers) cast to float32 with
                    Module.float() before the optimizer is built (config 7: everything trainable, full precision);
                    exclusive with V3_TRAINABLE_FP32 and V3_MASTER_FP32
  V3_MEM_OUT        JSONL: after every update_policy call (one micro-batch), the CUDA peak allocated memory
                    during that call (LeRobot resets the peak at the start of each call), the peak reserved
                    memory, the call's wall time and the loss (memory probe)
  --- added 2026-11-30 for config 5 (off by default, so configs 1-7 are unchanged) ---
  V3_SR=1           config 5: bf16 model/compute as config 2; LeRobot's AdamW with each bf16 weight's update computed
                    in fp32 from exact upcasts and written back to bf16 with unbiased STOCHASTIC ROUNDING, moments
                    stored bf16 (round-to-nearest) as in configs 2/4m, no master copy (stochastic_round.py); no
                    --resume (install() needs empty optimizer state; a crashed run is retrained, as 4m);
                    V3_SR_OUT = JSONL per probe step: bf16 weights changed by SR, its exact expectation, the
                    round-to-nearest counterfactual, SR time (math only) and the non-probe steps' SR time;
                    V3_SR_SEED = run seed the SR generator's seed is derived from (default: --seed, else 1000);
                    exclusive with V3_TRAINABLE_FP32, V3_MASTER_FP32 and V3_ALL_FP32
All other arguments are passed to lerobot-train untouched (e.g. --peft.* for config 6).
--- added 2026-11-30 for config 3 (all off by default, so configs 1, 2 and 4-7 are unchanged) ---
  V3_LAYER_CACHE=1  FULL PER-LAYER cache (cache/layer_cache.py) instead of the vision cache: post-RoPE K/V of the image +
                    language tokens for all 16 VLM layers, built in V3_CACHE_DIR inside the job right after LeRobot creates
                    the preprocessor (the build needs the run's own task tokenization), spot-checked, then installed.
                    Needs config 2's bf16 recipe: exclusive with V3_NO_CACHE, V3_TRAINABLE_FP32, V3_ALL_FP32, V3_MASTER_FP32
                    and V3_SR. With V3_EQUIV_TEST=1 the equivalence test compares the layer cache with the uncached forward.
  V3_LAYER_READ     worker (default: the DataLoader workers pread each row, prefetched like the images)
                    | main (synchronous read inside policy.forward; no prefetch)
  V3_LAYER_COLD     1 (default): drop each row from the page cache after reading it (every read from the NVMe) | 0
  V3_LAYER_LANG_SLOTS  valid (default: 13 language slots, 2.89 MB/frame) | max_length (all 48, 3.6 MB/frame)
  V3_STEP_OUT       JSONL per update (any config): LeRobot's data_s / prep_s / updt_s; send_s = accelerate's host-to-device
                    copy of the batch inside next(dl_iter) (so wait_s = data_s - send_s is the time spent waiting for the
                    DataLoader workers) and its K/V part (kv_h2d_s, kv_mb); the layer cache's main-mode read/H2D and
                    token-check seconds; the system-wide NVMe read MB since the previous update (H2)
"""
import json, os, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot.scripts.lerobot_train as T  # noqa: E402
from vision_cache import VisionCache, build_vision_cache, camera_order, install_cache  # noqa: E402
from precision_probe import UnchangedWeightProbe, group_of  # noqa: E402

NO_CACHE = os.environ.get("V3_NO_CACHE") == "1"
CACHE_DIR = None if NO_CACHE else os.environ["V3_CACHE_DIR"]
ALL_FP32 = os.environ.get("V3_ALL_FP32") == "1"
assert not (ALL_FP32 and (os.environ.get("V3_TRAINABLE_FP32") == "1" or os.environ.get("V3_MASTER_FP32") == "1")), \
    "V3_ALL_FP32 is exclusive with V3_TRAINABLE_FP32 and V3_MASTER_FP32"
RENAME = json.loads(os.environ["V3_RENAME"])
LAYER = os.environ.get("V3_LAYER_CACHE") == "1"
_lx = [k for k in ("V3_NO_CACHE", "V3_ALL_FP32", "V3_TRAINABLE_FP32", "V3_MASTER_FP32", "V3_SR") if os.environ.get(k) == "1"]
assert not (LAYER and _lx), f"V3_LAYER_CACHE needs a cache dir and config 2's bf16 recipe (exclusive with {_lx})"
if LAYER:
    import layer_cache as LC  # noqa: E402
    COLD = os.environ.get("V3_LAYER_COLD", "1") == "1"
KV_KEY = LC.KV_KEY if LAYER else None
STEP_OUT = os.environ.get("V3_STEP_OUT")
if STEP_OUT:
    import accelerate.data_loader as ADL  # noqa: E402
    _orig_send = ADL.send_to_device
STATE = {}
_orig_make_policy = T.make_policy
_orig_update = T.update_policy
_orig_save = T.save_checkpoint
_orig_prep = T._preprocess_dataset_batch
_orig_pp = T.make_pre_post_processors
_orig_dl = T.make_dataloaders


def census(model):
    """Trainable/frozen weights by group and dtype."""
    out = {}
    for n, p in model.named_parameters():
        k = f"{'trainable' if p.requires_grad else 'frozen'}:{group_of(n)}:{str(p.dtype).replace('torch.', '')}"
        c = out.setdefault(k, {"tensors": 0, "numel": 0})
        c["tensors"] += 1; c["numel"] += p.numel()
    return out


def cast_trainable_fp32(policy):
    """Hand cast (config 4/6): the action expert module as a whole (keeps its buffers consistent), then
    any other trainable tensor that is still not float32."""
    policy.model.vlm_with_expert.lm_expert.float()
    n = 0
    for _, p in policy.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float(); n += 1
    return n


def make_policy_cached(*args, **kwargs):
    policy = _orig_make_policy(*args, **kwargs)
    STATE["make_policy_kwargs"] = {k: kwargs[k] for k in ("ds_meta", "rename_map") if k in kwargs}
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if os.environ.get("V3_TRAINABLE_FP32") == "1":
        before = census(policy)
        extra = cast_trainable_fp32(policy)
        STATE["cast"] = {"before": before, "after": census(policy), "extra_tensors_cast": extra}
        print(f"[v3-fp32] trainable weights cast to float32: {json.dumps(STATE['cast']['after'])}", flush=True)
    if ALL_FP32:
        before = census(policy)
        policy.float()
        left = [n for n, p in policy.named_parameters() if p.dtype != torch.float32]
        left += [n for n, b in policy.named_buffers() if b.is_floating_point() and b.dtype != torch.float32]
        assert not left, f"[v3-allfp32] tensors still not float32: {left[:10]}"
        STATE["cast"] = {"before": before, "after": census(policy), "mode": "all_fp32"}
        print(f"[v3-allfp32] whole policy cast to float32: {json.dumps(STATE['cast']['after'])}", flush=True)
    if NO_CACHE:
        print("[v3-cache] disabled (V3_NO_CACHE=1): LeRobot's own vision path", flush=True)
        return policy
    if LAYER:  # config 3: built and installed in make_pre_post_processors_v3 (the build needs the preprocessor)
        STATE["policy"] = policy
        return policy
    t0 = time.time()
    if not os.path.exists(os.path.join(CACHE_DIR, "emb.npy")):
        ds = LeRobotDataset(os.environ["V3_DATA_REPO"], root=os.environ["V3_DATA_ROOT"], revision=os.environ["V3_DATA_REV"])
        cams = camera_order(policy, RENAME, set(ds.meta.camera_keys))
        meta = build_vision_cache(policy, ds, cams, CACHE_DIR, device=str(next(policy.parameters()).device),
                                  limit=os.environ.get("V3_CACHE_LIMIT"))
        print(f"[v3-cache] built {meta['n_frames']} frames x {len(cams)} cams in {meta['build_wall_s']} s "
              f"(GPU {meta['build_gpu_s']} s)", flush=True)
    # memory-mapped (file-backed, reclaimable) instead of a 16.5 GB anonymous copy: a full in-RAM load
    # triggered systemd-oomd on the shared desktop (2026-11-26 19:26)
    cache = VisionCache(CACHE_DIR, device=str(next(policy.parameters()).device), in_ram=False)
    STATE["cache"] = cache
    STATE["switch"] = install_cache(policy, cache)
    STATE["setup_s"] = round(time.time() - t0, 1)
    print(f"[v3-cache] installed ({cache.meta['n_frames']} frames, {cache.arr.nbytes/1e9:.2f} GB memory-mapped) setup {STATE['setup_s']} s", flush=True)
    return policy


def make_pre_post_processors_v3(*args, **kwargs):
    """Config 3: LeRobot's processors, then the layer cache is built (if missing) with exactly this preprocessor,
    spot-checked against a live prefill and installed. Still before the optimizer, the dataloader and the first
    step (lerobot_train.py 709-714), so the build counts in the run's wall time like config 2's."""
    pre, post = _orig_pp(*args, **kwargs)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    policy, t0 = STATE["policy"], time.time()
    ds = LeRobotDataset(os.environ["V3_DATA_REPO"], root=os.environ["V3_DATA_ROOT"], revision=os.environ["V3_DATA_REV"])
    cams = camera_order(policy, RENAME, set(ds.meta.camera_keys))
    slots = os.environ.get("V3_LAYER_LANG_SLOTS", "valid")

    def prep(b):  # the training loop's own preprocessing (lerobot_train.py 167-178)
        return _orig_prep(b, ds.meta.camera_keys, RENAME, pre)
    if not os.path.exists(os.path.join(CACHE_DIR, "meta.json")):
        meta = LC.build_layer_cache(policy, ds, prep, cams, CACHE_DIR, limit=os.environ.get("V3_CACHE_LIMIT"),
                                    log=lambda s: print(s, flush=True), lang_slots=slots)
        print(f"[v3-lcache] built {meta['n_frames']} frames ({meta['total_bytes'] / 1e9:.1f} GB) in {meta['build_wall_s']} s "
              f"(GPU {meta['build_gpu_s']} s, disk write {meta['build_write_s']} s)", flush=True)
    cache = LC.LayerCache(CACHE_DIR, cold=COLD)
    d = cache.meta["dataset"]
    assert d["repo_id"] in (None, os.environ["V3_DATA_REPO"]) and d["revision"] in (None, os.environ["V3_DATA_REV"]), d
    assert cache.meta.get("lang_slots_mode", "valid") == slots, f"cache has lang_slots={cache.meta.get('lang_slots_mode')}, run asks {slots}"
    spot = LC.spot_check(policy, ds, prep, cache)
    STATE["cache"] = cache
    STATE["switch"] = LC.install_layer_cache(policy, cache, cams)
    STATE["setup_s"] = round(time.time() - t0, 1)
    print(f"[v3-lcache] installed ({cache.meta['n_frames']} frames, {cache.meta['total_bytes'] / 1e9:.1f} GB on disk, "
          f"{cache.meta['bytes_per_frame']} B/frame, lang_slots={cache.meta['lang_slots']}, read="
          f"{os.environ.get('V3_LAYER_READ', 'worker')}, cold={COLD}) spot check {json.dumps(spot)} setup {STATE['setup_s']} s", flush=True)
    return pre, post


def make_dataloaders_v3(cfg, dataset, *args, **kwargs):
    """Config 3, worker read mode: each item also carries its cached K/V row, read in the DataLoader workers."""
    if os.environ.get("V3_LAYER_READ", "worker") == "worker":
        dataset = LC.KVDataset(dataset, CACHE_DIR, cold=COLD)
    return _orig_dl(cfg, dataset, *args, **kwargs)


def preprocess_v3(batch, *args, **kwargs):
    """LeRobot's preprocessor drops unknown keys (processor/converters.py 175-200): hold the K/V rows aside. They
    are already on the GPU: accelerate's DataLoaderShard moved the whole batch inside next(dl_iter) (accelerate
    data_loader.py 583-585), i.e. in LeRobot's data_s, timed separately by send_to_device_v3; .to() is a no-op."""
    kv = batch.pop(LC.KV_KEY, None)
    out = _orig_prep(batch, *args, **kwargs)
    if kv is not None:
        out[LC.KV_KEY] = kv.to(out["action"].device, non_blocking=True).view(torch.bfloat16)
    return out


def send_to_device_v3(batch, device, non_blocking=False, skip_keys=None):
    """V3_STEP_OUT (any config): accelerate's DataLoaderShard copies each batch to the GPU inside next(dl_iter),
    which LeRobot times as data_s (accelerate data_loader.py 583-585 with LeRobot's default non_blocking=False;
    lerobot_train.py 853-858). Time that copy, and its layer-cache K/V part, so that data_s - send_s is the time
    the step waited for the DataLoader workers (H2's 'storage does not keep up' signal), for configs 2 and 3 alike.
    The synchronizes cost ~nothing here: a blocking copy from pinned memory waits for the stream anyway."""
    cuda = torch.device(device).type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    sync()
    t0 = time.perf_counter()
    kv_s, kv_b = 0.0, 0
    if KV_KEY is not None and isinstance(batch, dict) and KV_KEY in batch:
        kv = batch[KV_KEY]
        kv_dev = _orig_send(kv, device, non_blocking=non_blocking)
        sync()
        kv_s, kv_b = time.perf_counter() - t0, kv.numel() * kv.element_size()
        out = _orig_send({k: v for k, v in batch.items() if k != KV_KEY}, device, non_blocking=non_blocking, skip_keys=skip_keys)
        out[KV_KEY] = kv_dev
    else:
        out = _orig_send(batch, device, non_blocking=non_blocking, skip_keys=skip_keys)
    sync()
    STATE["send"] = {"send_s": time.perf_counter() - t0, "kv_h2d_s": kv_s, "kv_bytes": kv_b}
    return out


def _nvme_read_mb():
    """System-wide MB read from whole NVMe namespaces (/proc/diskstats field 6 = sectors read; other users' reads
    count too)."""
    try:
        with open("/proc/diskstats") as f:
            rows = [x.split() for x in f]
        return sum(int(r[5]) for r in rows if r[2].startswith("nvme") and "p" not in r[2][4:]) * 512 / 1e6
    except (OSError, ValueError, IndexError):
        return None


def step_log(m, wall_s):
    """V3_STEP_OUT: one JSONL record per update (H2: is the step waiting for data?). period_s = wall time since the
    previous record (the real step period; LeRobot's step_s meter is reset at each log step)."""
    sw = STATE.get("switch") or {}
    snd = STATE.pop("send", None) or {}
    mb, prev = _nvme_read_mb(), STATE.get("disk_mb")
    now, last = time.perf_counter(), STATE.get("last_t")
    STATE["disk_mb"], STATE["last_t"] = mb, now
    STATE["steps_logged"] = STATE.get("steps_logged", 0) + 1
    data_s = m.dataloading_s.val
    rec = {"call": STATE["steps_logged"], "t": round(time.time(), 3), "period_s": None if last is None else round(now - last, 5),
           "data_s": round(data_s, 5), "send_s": round(snd["send_s"], 5) if snd else None,
           "wait_s": round(data_s - snd["send_s"], 5) if snd else None,
           "kv_h2d_s": round(snd.get("kv_h2d_s", 0.0), 5), "kv_mb": round(snd.get("kv_bytes", 0) / 1e6, 1),
           "prep_s": round(m.preprocessing_s.val, 5), "updt_s": round(m.update_s.val, 5), "wall_s": round(wall_s, 5),
           "lcache_main_read_s_total": round(sw.get("read_s", 0.0), 3), "lcache_main_h2d_s_total": round(sw.get("h2d_s", 0.0), 3),
           "lcache_tok_s_total": round(sw.get("tok_s", 0.0), 3),
           "nvme_read_mb": None if (mb is None or prev is None) else round(mb - prev, 1)}
    with open(STEP_OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def update_policy_equiv(train_metrics, policy, batch, *args, **kwargs):
    """Same batch, same noise and time: loss and every trainable gradient, uncached vs cached."""
    if LAYER:  # config 3 (layer_cache.equivalence_report): same test, plus the cached K/V vs the uncached forward's own
        rep = LC.equivalence_report(policy, batch, STATE["switch"], STATE["cache"])
        path = os.environ.get("V3_EQUIV_OUT", os.path.join(CACHE_DIR, "equivalence.json"))
        json.dump(rep, open(path, "w"), indent=1)
        print("[v3-equiv] " + json.dumps({k: v for k, v in rep.items() if k not in ("cache_meta", "kv_vs_uncached_forward")}), flush=True)
        print("[v3-equiv] kv " + json.dumps({k: v for k, v in rep["kv_vs_uncached_forward"].items() if k != "per_layer"}), flush=True)
        sys.exit(0)
    pol = getattr(policy, "module", policy)
    sw = STATE["switch"]
    torch.manual_seed(0)
    a = batch["action"]
    noise = torch.randn(a.shape[0], pol.config.chunk_size, pol.config.max_action_dim, device=a.device)
    tm = torch.rand(a.shape[0], device=a.device) * 0.999 + 0.001
    out = {}
    vwe = pol.model.vlm_with_expert
    patched_embed = vwe.embed_image  # the cache-aware wrapper installed by install_cache
    def per_sample_embed(image):  # noise-floor mode: same uncached math, vision encoder run one sample at a time
        return torch.cat([patched_embed(image[i:i + 1]) for i in range(image.shape[0])], 0)
    for mode in ["uncached", "uncached_repeat", "uncached_per_sample", "cached"]:
        sw["enabled"] = mode == "cached"
        vwe.embed_image = per_sample_embed if mode == "uncached_per_sample" else patched_embed
        pol.zero_grad(set_to_none=True)
        loss, _ = pol.forward(dict(batch), noise=noise.clone(), time=tm.clone())
        loss.backward()
        out[mode] = {"loss": loss.detach().float().item(),
                     "grads": {n: p.grad.detach().float().clone() for n, p in pol.named_parameters() if p.requires_grad and p.grad is not None}}
    def cmp(m1, m2):
        g1, g2 = out[m1]["grads"], out[m2]["grads"]
        assert g1.keys() == g2.keys()
        per = {n: float((g1[n] - g2[n]).abs().max() / (g1[n].abs().max() + 1e-12)) for n in g1}
        tot = torch.sqrt(sum((g.double() ** 2).sum() for g in g1.values()))
        dif = torch.sqrt(sum(((g1[n] - g2[n]).double() ** 2).sum() for n in g1))
        return {"loss_abs_diff": abs(out[m1]["loss"] - out[m2]["loss"]), "grad_global_rel_l2": float(dif / tot),
                "grad_worst_tensor_rel_max": max(per.values()), "grad_worst_tensor": max(per, key=per.get),
                "bit_identical_tensors": sum(1 for n in g1 if torch.equal(g1[n], g2[n])), "n_tensors": len(g1)}
    rep = {"batch_size": int(a.shape[0]), "losses": {m: out[m]["loss"] for m in out},
           "cached_vs_uncached": cmp("uncached", "cached"),
           "noise_floor_repeat": cmp("uncached", "uncached_repeat"),
           "noise_floor_per_sample_vision": cmp("uncached", "uncached_per_sample"),
           "cache_hits": STATE["cache"].hits, "cache_meta": STATE["cache"].meta}
    c, f = rep["cached_vs_uncached"]["grad_global_rel_l2"], rep["noise_floor_per_sample_vision"]["grad_global_rel_l2"]
    rep["verdict"] = {"cached_rel_l2": c, "noise_floor_rel_l2": f, "within_2x_noise_floor": bool(c <= 2 * max(f, 1e-9))}
    path = os.environ.get("V3_EQUIV_OUT", os.path.join(CACHE_DIR, "equivalence.json"))
    json.dump(rep, open(path, "w"), indent=1)
    print("[v3-equiv] " + json.dumps({k: v for k, v in rep.items() if k != "cache_meta"}), flush=True)
    sys.exit(0)


PROBE = None
if os.environ.get("V3_PROBE_EVERY"):
    PROBE = UnchangedWeightProbe(os.environ["V3_PROBE_OUT"], every=int(os.environ["V3_PROBE_EVERY"]))
MASTER = None
if os.environ.get("V3_MASTER_FP32") == "1":  # config 4m (master_copy.py); incompatible with the hand cast
    assert os.environ.get("V3_TRAINABLE_FP32") != "1", "V3_MASTER_FP32 and V3_TRAINABLE_FP32 are exclusive"
    from master_copy import MasterCopy  # noqa: E402
    MASTER = MasterCopy(os.environ.get("V3_MASTER_OUT"), PROBE)
SR = None
if os.environ.get("V3_SR") == "1":  # config 5 (stochastic_round.py)
    _excl = [k for k in ("V3_TRAINABLE_FP32", "V3_MASTER_FP32", "V3_ALL_FP32") if os.environ.get(k) == "1"]
    assert not _excl, f"V3_SR is exclusive with {_excl}"
    from stochastic_round import StochasticRoundingAdamW  # noqa: E402

    def _run_seed():  # LeRobot's TrainPipelineConfig.seed defaults to 1000 (lerobot/configs/train.py l.141)
        for i, a in enumerate(sys.argv):
            if a.startswith("--seed="):
                return a.split("=", 1)[1]
            if a == "--seed" and i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return "1000"
    SR = StochasticRoundingAdamW(os.environ.get("V3_SR_OUT"), PROBE, run_seed=int(os.environ.get("V3_SR_SEED") or _run_seed()))


def update_policy_v3(train_metrics, policy, batch, optimizer, *args, **kwargs):
    """First call: census (+ dtype assertion), keep the first batch for the round-trip test, install the
    probe. Then LeRobot's own update_policy, unchanged."""
    if not STATE.get("first_step_done"):
        STATE["first_step_done"] = True
        if os.environ.get("V3_ROUNDTRIP") == "1":  # test runs only (holds one batch on the GPU)
            STATE["first_batch"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        c = census(policy)
        rep = {"census_at_first_step": c, "cast": STATE.get("cast"), "policy_type": type(policy).__name__,
               "optimizer": type(getattr(optimizer, "optimizer", optimizer)).__name__,
               "n_param_groups": len(optimizer.param_groups),
               "optimizer_params": sum(p.numel() for g in optimizer.param_groups for p in g["params"])}
        exp = os.environ.get("V3_EXPECT_TRAINABLE_DTYPE")
        bad = [k for k in c if k.startswith("trainable:") and exp and not k.endswith(":" + exp)]
        rep["expect_trainable_dtype"] = exp; rep["violations"] = bad
        if os.environ.get("V3_CENSUS_OUT"):
            json.dump(rep, open(os.environ["V3_CENSUS_OUT"], "w"), indent=1)
        print("[v3-census] " + json.dumps(rep), flush=True)
        if bad:
            raise SystemExit(f"[v3-census] trainable weights not {exp}: {bad}")
        if PROBE is not None:
            PROBE.names = {id(p): n for n, p in policy.named_parameters()}
    if SR is not None and not SR.installed:  # config 5: patches the INNER torch step, so the probe stays outermost
        info = SR.install(optimizer, {id(p): n for n, p in policy.named_parameters()})
        print("[v3-sr] " + json.dumps(info), flush=True)
        if os.environ.get("V3_CENSUS_OUT"):
            rep = json.load(open(os.environ["V3_CENSUS_OUT"])); rep["stochastic_rounding"] = info
            json.dump(rep, open(os.environ["V3_CENSUS_OUT"], "w"), indent=1)
        assert info["sr_tensors"] > 0, "no bf16 trainable weights found for stochastic rounding"
    if PROBE is not None:
        PROBE.wrap(optimizer)
    if MASTER is not None and not getattr(optimizer, "_v3_master", False):  # outermost wrapper (after the probe)
        info = MASTER.install(optimizer, {id(p): n for n, p in policy.named_parameters()})
        print("[v3-master] " + json.dumps(info), flush=True)
        if os.environ.get("V3_CENSUS_OUT"):
            rep = json.load(open(os.environ["V3_CENSUS_OUT"])); rep["master_copy"] = info
            json.dump(rep, open(os.environ["V3_CENSUS_OUT"], "w"), indent=1)
        assert info["master_tensors"] > 0, "no bf16 trainable weights found for the master copy"
    if not os.environ.get("V3_MEM_OUT"):
        if not STEP_OUT:
            return _orig_update(train_metrics, policy, batch, optimizer, *args, **kwargs)
        t0 = time.perf_counter()
        out = _orig_update(train_metrics, policy, batch, optimizer, *args, **kwargs)
        step_log(out[0] if isinstance(out, tuple) else out, time.perf_counter() - t0)
        return out
    torch.cuda.synchronize(); t0 = time.time()
    out = _orig_update(train_metrics, policy, batch, optimizer, *args, **kwargs)
    torch.cuda.synchronize()
    STATE["calls"] = STATE.get("calls", 0) + 1
    m = out[0] if isinstance(out, tuple) else out
    loss = getattr(getattr(m, "loss", None), "val", None)
    rec = {"call": STATE["calls"], "wall_s": round(time.time() - t0, 4),
           "max_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
           "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
           "batch": int(batch["action"].shape[0]), "loss": None if loss is None else float(loss)}
    with open(os.environ["V3_MEM_OUT"], "a") as f:
        f.write(json.dumps(rec) + "\n")
    return out


@torch.no_grad()
def roundtrip_all_fp32(loaded, pdir, b, noise, tm):
    """Config 7 only (V3_ALL_FP32=1): turn the LeRobot-loaded policy into what eval/eval_fp32_expert.py with
    V3_EVAL_ALL_FP32=1 evaluates (Module.float(), then every tensor of model.safetensors reloaded with strict keys and
    checked bit-exactly, eval/fp32_reload.py) and measure the loss on the same batch, noise and time. Expected:
    loss_reloaded_all_fp32 == loss_in_memory up to TF32/cuDNN nondeterminism. Never raises (the record says why)."""
    out = {}
    try:
        ed = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")
        if ed not in sys.path:
            sys.path.insert(0, ed)
        import fp32_reload as R
        loaded.float()
        rep = R.reload_and_check(loaded, R.load_safetensors(os.path.join(pdir, "model.safetensors")))
        out["all_fp32_reload_ok"] = rep["ok"]
        out["all_fp32_reload"] = {k: v for k, v in rep.items() if not k.endswith("_examples")}
        if rep["ok"]:
            out["loss_reloaded_all_fp32"] = float(loaded(dict(b), noise=noise.clone(), time=tm.clone())[0])
    except Exception as e:  # recorded, not raised: the smoke's other measurements stay valid
        out["all_fp32_error"] = f"{type(e).__name__}: {e}"[:1000]
    return out


@torch.no_grad()
def roundtrip(checkpoint_dir, policy):
    """Reload the checkpoint the way lerobot-eval does (factory make_policy from the saved config) and compare
    the flow-matching loss on the first training batch with fixed noise and time."""
    from lerobot.configs.policies import PreTrainedConfig
    pdir = os.path.join(str(checkpoint_dir), "pretrained_model")
    cfg = PreTrainedConfig.from_pretrained(pdir)
    cfg.pretrained_path = pdir
    loaded = _orig_make_policy(cfg=cfg, **STATE["make_policy_kwargs"])
    loaded.eval()
    was_training = policy.training
    policy.eval()
    b = STATE["first_batch"]
    pol = getattr(policy, "module", policy)
    base = pol.get_base_model() if hasattr(pol, "get_base_model") else pol
    g = torch.Generator(device="cuda").manual_seed(0)
    a = b["action"]
    noise = torch.randn(a.shape[0], base.config.chunk_size, base.config.max_action_dim, device=a.device, generator=g)
    tm = torch.rand(a.shape[0], device=a.device, generator=g) * 0.999 + 0.001
    sw = STATE.get("switch")
    if sw is not None:
        sw["enabled"] = False  # same uncached vision path for both models
    try:
        l_mem = float(pol(dict(b), noise=noise.clone(), time=tm.clone())[0])
        l_load = float(loaded(dict(b), noise=noise.clone(), time=tm.clone())[0])
        loaded_census = census(loaded)
        lbase = loaded.get_base_model() if hasattr(loaded, "get_base_model") else loaded
        lbase.model.vlm_with_expert.lm_expert.float()
        for n, p in loaded.named_parameters():
            if p.dtype == torch.bfloat16 and ("lora_" in n or "modules_to_save" in n):
                p.data = p.data.float()
        l_load32 = float(loaded(dict(b), noise=noise.clone(), time=tm.clone())[0])
        all32 = {}
        if ALL_FP32:  # config 7 (fixer 2026-11-30): the secondary eval's load = LeRobot load + .float() + bit-exact reload
            all32 = roundtrip_all_fp32(loaded, pdir, b, noise, tm)
    finally:
        if sw is not None:
            sw["enabled"] = True
        policy.train(was_training)
    rec = {"checkpoint": str(checkpoint_dir), "loss_in_memory": l_mem, "loss_reloaded_as_loaded": l_load,
           "loss_reloaded_expert_fp32": l_load32, "loaded_type": type(loaded).__name__, "loaded_census": loaded_census,
           "files": sorted(os.listdir(pdir)), **all32}
    with open(os.environ.get("V3_ROUNDTRIP_OUT", os.path.join(str(checkpoint_dir), "roundtrip.jsonl")), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("[v3-roundtrip] " + json.dumps({k: v for k, v in rec.items() if k != "loaded_census"}), flush=True)
    del loaded
    torch.cuda.empty_cache()


def save_checkpoint_v3(*args, **kwargs):
    out = _orig_save(*args, **kwargs)
    roundtrip(kwargs["checkpoint_dir"], kwargs["policy"])
    return out


T.make_policy = make_policy_cached
if LAYER:
    T.make_pre_post_processors = make_pre_post_processors_v3
    T.make_dataloaders = make_dataloaders_v3
    T._preprocess_dataset_batch = preprocess_v3
if STEP_OUT:
    ADL.send_to_device = send_to_device_v3
if os.environ.get("V3_EQUIV_TEST") == "1":
    T.update_policy = update_policy_equiv
else:
    T.update_policy = update_policy_v3
if os.environ.get("V3_ROUNDTRIP") == "1":
    T.save_checkpoint = save_checkpoint_v3

if __name__ == "__main__":
    T.main()
