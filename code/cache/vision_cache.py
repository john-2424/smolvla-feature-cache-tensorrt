"""v3 · Part 1 · Training-time cache of SmolVLA's frozen vision encoder (config 2).

Idea: with the default recipe the vision encoder (+ connector) is frozen and in eval mode, and the
dataset applies no image augmentation, so for a given frame its output never changes during
training. We compute it once per (frame, camera) and reuse it every epoch instead of recomputing it
every step (it is ~75% of the forward pass).

Exactness conditions (asserted): vision encoder and connector frozen (requires_grad False) and in eval
mode; dataset image_transforms disabled; same preprocessing as `SmolVLAPolicy.prepare_images`
(resize-with-pad to 512, [0,1] -> [-1,1]); stored in the encoder's own dtype (bf16, bit pattern kept).

Layout: <dir>/emb.npy  uint16 memmap [N_frames, n_cams, 64, 960] (bf16 bits), row = dataset 'index'
        <dir>/meta.json  provenance (dataset repo/revision, camera order, policy weights hash, timings)
"""
import hashlib, json, os, time

import numpy as np
import torch

from lerobot.policies.common.vla_utils import resize_with_pad


def vision_weights_hash(policy) -> str:
    vm = policy.model.vlm_with_expert.get_vlm_model()
    h = hashlib.sha256()
    for mod in (vm.vision_model, vm.connector):
        for n, p in sorted(mod.state_dict().items()):
            h.update(n.encode()); h.update(p.detach().float().cpu().numpy().tobytes()[:4096]); h.update(str(tuple(p.shape)).encode())
    return h.hexdigest()[:16]


def check_frozen(policy):
    vm = policy.model.vlm_with_expert.get_vlm_model()
    for mod in (vm.vision_model, vm.connector):
        assert not any(p.requires_grad for p in mod.parameters()), "vision encoder/connector must be frozen for an exact cache"
    assert not vm.vision_model.training, "vision encoder must be in eval mode"


def camera_order(policy, rename_map, dataset_keys):
    """Dataset camera keys in the order prepare_images uses: policy.image_features filtered to the
    cameras present in the batch (missing ones are skipped because empty_cameras == 0)."""
    inv = {v: k for k, v in rename_map.items()}
    out = [inv.get(k, k) for k in policy.config.image_features if inv.get(k, k) in dataset_keys]
    assert policy.config.empty_cameras == 0, "empty camera slots would change the image token layout"
    return out


@torch.no_grad()
def build_vision_cache(policy, dataset, cam_keys, out_dir, batch_size=64, num_workers=8, device="cuda", limit=None):
    """Run the frozen encoder over every frame once. Returns meta (incl. wall time and GPU seconds)."""
    check_frozen(policy)
    assert getattr(dataset, "image_transforms", None) is None, "dataset image_transforms must be disabled"
    os.makedirs(out_dir, exist_ok=True)
    vwe = policy.model.vlm_with_expert
    w, h = policy.config.resize_imgs_with_padding
    n = len(dataset) if not limit else min(int(limit), len(dataset))
    if limit:
        dataset = torch.utils.data.Subset(dataset, range(n))  # test builds only: first n rows
    path = os.path.join(out_dir, "emb.npy.partial")
    mm = None
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=True)
    t0 = time.time(); gpu_s = 0.0; seen = 0
    for b in loader:
        idx = b["index"].long()
        assert torch.equal(idx, torch.arange(seen, seen + len(idx))), "dataset 'index' must equal the row position"
        embs = []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for k in cam_keys:
            img = b[k].to(device, non_blocking=True)
            if img.dtype == torch.uint8:
                img = img.to(torch.float32) / 255.0
            img = resize_with_pad(img, h, w, pad_value=0)
            img = img * 2.0 - 1.0
            embs.append(vwe.embed_image(img))
        e = torch.stack(embs, 1)  # (B, n_cams, 64, 960) in the encoder dtype
        ev1.record(); torch.cuda.synchronize(); gpu_s += ev0.elapsed_time(ev1) / 1000
        assert e.dtype == torch.bfloat16, f"expected bf16 encoder output, got {e.dtype}"
        if mm is None:
            mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16, shape=(n, *e.shape[1:]))
        mm[seen:seen + len(idx)] = e.view(torch.int16).cpu().numpy().view(np.uint16)
        seen += len(idx)
    mm.flush(); del mm
    os.replace(path, os.path.join(out_dir, "emb.npy"))
    meta = {"n_frames": n, "cams": cam_keys, "dtype": "bfloat16(bits as uint16)", "shape_per_frame": list(e.shape[1:]),
            "bytes_per_frame": int(np.prod(e.shape[1:]) * 2), "resize": [h, w], "vision_hash": vision_weights_hash(policy),
            "dataset": {"repo_id": getattr(getattr(dataset, "dataset", dataset), "repo_id", None), "revision": getattr(getattr(dataset, "dataset", dataset), "revision", None)}, "limit": limit,
            "build_wall_s": round(time.time() - t0, 1), "build_gpu_s": round(gpu_s, 1), "batch_size": batch_size,
            "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return meta


class VisionCache:
    def __init__(self, out_dir, device="cuda", in_ram=True):
        self.meta = json.load(open(os.path.join(out_dir, "meta.json")))
        arr = np.load(os.path.join(out_dir, "emb.npy"), mmap_mode=None if in_ram else "r")
        self.arr = arr
        self.device = device
        self.hits = 0

    def lookup(self, index: torch.Tensor) -> torch.Tensor:
        idx = index.detach().long().cpu().numpy()
        x = torch.from_numpy(np.ascontiguousarray(self.arr[idx])).view(torch.bfloat16)
        self.hits += len(idx)
        return x.pin_memory().to(self.device, non_blocking=True)


def install_cache(policy, cache: VisionCache, expect_hash=True):
    """Make policy.forward use cached image embeddings when the batch carries 'index'.

    prepare_images is replaced by a cheap stand-in in cached mode (its resize output would be thrown
    away), and embed_image pops the cached per-camera embeddings in the policy's camera order.
    Inference paths (select_action / predict_action_chunk) are untouched.
    """
    check_frozen(policy)
    if expect_hash:
        assert cache.meta["vision_hash"] == vision_weights_hash(policy), "cache was built with different vision weights"
    vwe = policy.model.vlm_with_expert
    orig_forward, orig_embed, orig_prep = policy.forward, vwe.embed_image, policy.prepare_images
    state = {"queue": None, "enabled": True}

    def embed_image(image):
        if state["queue"]:
            return state["queue"].pop(0)
        return orig_embed(image)

    def prepare_images(batch):
        if state["queue"] is None:
            return orig_prep(batch)
        b = batch["index"].shape[0]
        n = len(state["queue"])
        dev = state["queue"][0].device
        return [torch.empty(b, 1, device=dev) for _ in range(n)], [torch.ones(b, dtype=torch.bool, device=dev) for _ in range(n)]

    def forward(batch, *args, **kwargs):
        if not state["enabled"] or "index" not in batch:
            return orig_forward(batch, *args, **kwargs)
        e = cache.lookup(batch["index"])
        state["queue"] = [e[:, c] for c in range(e.shape[1])]
        try:
            return orig_forward(batch, *args, **kwargs)
        finally:
            assert not state["queue"], "not every cached camera was consumed"
            state["queue"] = None

    policy.forward = forward
    vwe.embed_image = embed_image
    policy.prepare_images = prepare_images
    return state
