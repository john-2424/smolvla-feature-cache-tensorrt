# SPDX-License-Identifier: Apache-2.0
# Portions of this file are adapted from LeRobot (https://github.com/huggingface/lerobot),
# commit e5be0c16be1df4ae004abb4167842a7456c4cd54, Copyright 2025 The HuggingFace Inc. team,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified for this project: the functions named in THIRD_PARTY.md section 1 were rewritten
# (explicit K/V tensors instead of DynamicCache, cat-based RoPE, host-side time embedding / cache reads).
# The rest of the file is original work under the same licence. See NOTICE.
"""v3 · Part 1 · Config 3: FULL PER-LAYER cache of SmolVLA's frozen image+language prefix (H2).

What. For every dataset frame we store, for each of the 16 VLM layers, the post-RoPE keys and the values of the
image and language tokens (the "prefix" minus the state token). Training then runs only what can change:
the state token (1 token, live, because state_proj is trainable) through the 16 frozen VLM layers, attending to
the cached prefix K/V, and the action expert (trainable) attending to [cached prefix K/V ; live state K/V].

Why it is exact (LeRobot main e5be0c16, src/lerobot/policies/smolvla/; smolvla_base config.json):
  - Recipe: train_expert_only=True and freeze_vision_encoder=True -> the whole VLM is frozen and in eval mode
    (smolvlm_with_expert.py 156-164, 197-204); the eager attention has no dropout (529-574).
  - Masks: embed_prefix gives image and language tokens att-mask 0 and the state token 1 (modeling_smolvla.py
    628-682); make_att_2d_masks (common/vla_utils.py 60-89) lets token i see j only if cumsum[j] <= cumsum[i], so
    image/language tokens never see the state or action tokens. Their hidden states, hence their K and V in every
    layer, are a function of (frame images, task tokens) and frozen weights only.
  - Positions: position_ids = cumsum(pad_masks) - 1 (modeling_smolvla.py 761); padding is on the right of the
    language (pad_language_to="max_length", padding_side="right", processor_smolvla.py 69-74), so a valid token's
    position never depends on padding or on the batch. RoPE (smolvlm_with_expert.py 42-65) is elementwise per token.
  - Dtype: the VLM projects in bf16 and apply_rope returns its input dtype, so the cached K/V are the exact bf16
    tensors the expert consumes, PROVIDED the expert is bf16 too. In the joint self-attention layers the VLM and
    expert K are concatenated BEFORE RoPE (smolvlm_with_expert.py 259-274); an fp32 expert (config 4, V3_ALL_FP32)
    would promote them to fp32 and the bf16 cache would no longer be the uncached value -> asserted bf16.
  - Pads: language pad tokens are masked as keys for every query (pad_2d_masks, vla_utils.py 88), so their K/V get
    probability exactly 0. By default (lang_slots="valid") we store only S = max valid language tokens over ALL the
    dataset's tasks (13 for LIBERO-Object, not 48; computed over every task even when the build is limited, so the
    equivalence smoke has the full run's layout) and fill the rest with zeros at run time, keeping the uncached tensor
    shapes. lang_slots="max_length" (V3_LAYER_LANG_SLOTS) stores all 48 slots = the 3.6 MB/frame layout planned first;
    the 2.89 MB default is the same math with 20% less I/O.
What remains different from the uncached forward: GEMM/attention shapes (1 state row instead of 177 prefix rows,
cache built at batch 64 in LeRobot's inference prefill) -> bit-level bf16 differences only. The equivalence mode
measures them against the noise floor of re-batching the uncached forward (same criterion as config 2).

Differences from config 2 (vision_cache.py): config 2 caches the vision encoder output (64 x 960 per camera,
245,760 B per frame, 16.5 GB) and still runs the 16 VLM layers forward AND backward over all 177 prefix tokens
(the state token is concatenated into the prefix stream, so autograd back-propagates through the whole prefix).
Config 3 removes all of that; it reads 16 x 2 x (128 + 13) x 5 x 64 bf16 = 2,887,680 B per frame (193 GB for
66,984 frames) instead, from disk, every step. H2 = whether storage keeps up.

Build: inside the job, on the training GPU, through the SAME preprocessing as training (lerobot_train
_preprocess_dataset_batch + the policy preprocessor: rename, normalize, NewLine, tokenizer) and LeRobot's own
inference prefill (modeling_smolvla.py 796-808 -> DynamicCache of post-RoPE K/V for every layer).
Layout (<dir>):  kv.npy           int16 .npy [N, 16, 2, T, 5, 64] = bf16 bits of (K post-RoPE, V); row = dataset 'index'
                 lang_tokens.npy  int32 [N, S] (the task tokens each row was built with; checked every step)
                 lang_valid.npy   int16 [N]    valid language tokens per row
                 meta.json        provenance + integrity (dataset, weights hash, layout, timings, spot check)
Read path: 'worker' (default) = the DataLoader workers pread each row (KVDataset, with LeRobot's batched
__getitems__ kept), so reads are prefetched in parallel exactly like images; accelerate's DataLoaderShard then
moves the batch, K/V included, to the GPU inside next(dl_iter) (accelerate data_loader.py 583-585), i.e. inside
LeRobot's data_s; the launcher times that copy separately (V3_STEP_OUT kv_h2d_s). 'main' = synchronous read inside
policy.forward (no prefetch; H2 ablation). Cold reads (default): POSIX_FADV_DONTNEED after every row, so each run
reads from the NVMe whatever other users hold in RAM (deterministic H2 regime; no page-cache eviction of other
users; review fix-config3). cold=False keeps the natural page cache.
Switches: V3_LAYER_CACHE=1 (launcher) enables it; install_layer_cache returns {'enabled': bool} for the
equivalence test; inference (select_action / sample_actions) is never touched.
"""
import hashlib, json, os, shutil, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

KV_KEY = "v3_layer_kv"  # batch key; popped around the LeRobot preprocessor, which drops unknown keys (converters.py 175)
LEROBOT_REF = "huggingface/lerobot e5be0c16be1df4ae004abb4167842a7456c4cd54"


def _vwe(policy):
    return policy.model.vlm_with_expert


def check_recipe(policy):
    """Conditions under which the prefix K/V are a pure function of (frame, task) (see module docstring)."""
    cfg, vwe = policy.config, _vwe(policy)
    vm = vwe.get_vlm_model()
    assert cfg.train_expert_only and cfg.freeze_vision_encoder, "layer cache needs train_expert_only and a frozen vision encoder"
    assert not any(p.requires_grad for p in vwe.vlm.parameters()), "every VLM weight must be frozen"
    assert not vwe.vlm.training and not vm.vision_model.training, "the VLM must be in eval mode"
    assert cfg.prefix_length <= 0, "prefix_length > 0 pads AFTER the state token (modeling_smolvla.py 689-692)"
    assert cfg.empty_cameras == 0, "empty camera slots would change the image token layout"
    assert not getattr(cfg, "compile_model", False), "compiled forward not supported"
    l0 = vm.text_model.layers[0].self_attn
    assert l0.k_proj.weight.dtype == torch.bfloat16, f"VLM K/V must be bf16, got {l0.k_proj.weight.dtype}"
    for i, layer in enumerate(vwe.lm_expert.layers):
        assert layer.self_attn.q_proj.weight.dtype == torch.bfloat16, (
            f"expert layer {i} is {layer.self_attn.q_proj.weight.dtype}: an fp32 expert promotes the VLM K to fp32 before "
            "RoPE in the joint layers (smolvlm_with_expert.py 259-274), so a bf16 cache would not be exact")


def prefix_weights_hash(policy) -> str:
    """Hash of every frozen VLM tensor the prefix depends on (vision, connector, embeddings, 16 text layers)."""
    vm = _vwe(policy).get_vlm_model()
    h = hashlib.sha256()
    for n, p in sorted(vm.state_dict().items()):
        h.update(n.encode()); h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().flatten()[:2048].float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


@torch.no_grad()
def prefix_kv(policy, batch):
    """LeRobot's own inference prefill on a preprocessed batch (modeling_smolvla.py 796-808, with prepare_images /
    prepare_state as in _get_action_chunk 213-216). Returns kv [B, L, 2, P, H, D] bf16 (post-RoPE K, V of every
    prefix token except the state token, which is last), n_img (image tokens), lang tokens, lang masks."""
    m, vwe = policy.model, _vwe(policy)
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lt, lm = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lt, lm, state=state)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    _, pkv = vwe.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                         inputs_embeds=[prefix_embs, None], use_cache=True)
    P = prefix_embs.shape[1] - 1
    n_img = P - lt.shape[1]
    assert bool((prefix_att_masks[:, :P] == 0).all()) and bool((prefix_att_masks[:, P] == 1).all()), "unexpected prefix layout"
    assert bool(prefix_pad_masks[:, :n_img].all()), "image tokens must all be valid"
    # DynamicCache stores [B, H, S, D] (smolvlm_with_expert.py 281-289); we keep LeRobot's module layout [B, S, H, D]
    k = torch.stack([pkv.layers[i].keys for i in range(vwe.num_vlm_layers)], 1)
    v = torch.stack([pkv.layers[i].values for i in range(vwe.num_vlm_layers)], 1)
    kv = torch.stack([k, v], 2)[:, :, :, :, :P].transpose(3, 4)
    assert kv.dtype == torch.bfloat16, kv.dtype
    return kv, n_img, lt, lm


def _pwrite_all(fd, arr, offset):
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    while len(mv):
        n = os.pwrite(fd, mv, offset)
        mv, offset = mv[n:], offset + n


@torch.no_grad()
def build_layer_cache(policy, dataset, preprocess, cams, out_dir, batch_size=64, num_workers=8, limit=None, log=print,
                      lang_slots="valid"):
    """Run LeRobot's prefill over every frame once and write the per-layer K/V. `preprocess` = the training
    preprocessing (lerobot_train._preprocess_dataset_batch bound to the run's preprocessor); `cams` = dataset camera
    keys in the policy's order (vision_cache.camera_order); lang_slots = "valid" (S = max valid task tokens) or
    "max_length" (all 48 slots, pads stored as zeros). Returns meta."""
    from torch.utils.data import DataLoader, Subset
    from torch.utils.data._utils.collate import default_collate
    check_recipe(policy)
    assert lang_slots in ("valid", "max_length"), lang_slots
    assert getattr(dataset, "image_transforms", None) is None, "dataset image_transforms must be disabled"
    n = len(dataset) if not limit else min(int(limit), len(dataset))
    os.makedirs(out_dir, exist_ok=True)
    cuda = torch.cuda.is_available() and next(policy.parameters()).is_cuda
    t0 = time.time()
    # 1) language slots S and the layout: one frame per task of the WHOLE dataset (not only the first n rows, so a
    #    limited build has the full build's S) through the real preprocessing and prefill
    # select_columns first: a plain hf_dataset["task_index"] runs LeRobot's transform on every row, images included
    # (182 s vs 0.8 s on libero_object_image, same values; checked 2026-11-30)
    ti = np.asarray(dataset.hf_dataset.select_columns(["task_index"])["task_index"])
    firsts = [int(np.argmax(ti == t)) for t in np.unique(ti)]
    kv0, n_img, _, lm0 = prefix_kv(policy, preprocess(default_collate([dataset[i] for i in firsts])))
    S = int(lm0.sum(1).max()) if lang_slots == "valid" else int(lm0.shape[1])
    _, L, _, _, H, D = kv0.shape
    T = n_img + S
    shape = (n, L, 2, T, H, D)
    bpf = int(np.prod(shape[1:])) * 2
    need = n * bpf
    free = shutil.disk_usage(out_dir).free
    assert free > need + 30e9, f"not enough disk for the layer cache: need {need/1e9:.1f} GB + 30 GB margin, free {free/1e9:.1f} GB"
    log(f"[v3-lcache] building {n} frames: {L} layers x K,V x {T} tokens ({n_img} image + {S} language) x {H}x{D} bf16 "
        f"= {bpf} B/frame, {need/1e9:.1f} GB -> {out_dir}")
    part = os.path.join(out_dir, "kv.npy.partial")
    mm = np.lib.format.open_memmap(part, mode="w+", dtype=np.int16, shape=shape)  # header + sparse file
    off = mm.offset
    del mm
    tokens = np.zeros((n, S), np.int32); nvalid = np.zeros(n, np.int16)
    fd = os.open(part, os.O_WRONLY)
    ds = Subset(dataset, range(n)) if limit else dataset
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, shuffle=False, pin_memory=cuda)
    writer = ThreadPoolExecutor(1)
    pending, seen, gpu_s, since_sync = None, 0, 0.0, 0
    wr = {"s": 0.0}

    def write(host, offset):  # background thread: overlaps the disk write with the next batch's GPU work
        t = time.time()
        _pwrite_all(fd, host, offset)
        wr["s"] += time.time() - t

    for b in loader:
        idx = b["index"].long()
        assert torch.equal(idx, torch.arange(seen, seen + len(idx))), "dataset 'index' must equal the row position"
        if cuda:
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); ev0.record()
        else:
            tc = time.time()
        kv, n_img_b, lt, lm = prefix_kv(policy, preprocess(b))
        assert n_img_b == n_img and kv.shape[3] >= T
        nv = lm.sum(1)
        ar = torch.arange(lm.shape[1], device=lm.device)
        assert torch.equal(lm.bool(), ar[None] < nv[:, None]), "language padding must be on the right"
        assert int(nv.max()) <= S, f"a frame has {int(nv.max())} language tokens > S={S}"
        valid = torch.cat([torch.ones(len(idx), n_img, dtype=torch.bool, device=lm.device), ar[None, :S] < nv[:, None]], 1)
        kv = torch.where(valid[:, None, None, :, None, None], kv[:, :, :, :T], torch.zeros((), dtype=kv.dtype, device=kv.device))
        host = kv.contiguous().view(torch.int16).cpu().numpy()
        if cuda:
            ev1.record(); torch.cuda.synchronize(); gpu_s += ev0.elapsed_time(ev1) / 1000
        else:
            gpu_s += time.time() - tc
        tokens[seen:seen + len(idx)] = lt[:, :S].cpu().numpy(); nvalid[seen:seen + len(idx)] = nv.cpu().numpy()
        if pending is not None:
            pending.result()
        pending = writer.submit(write, host, off + seen * bpf)
        seen += len(idx); since_sync += len(idx) * bpf
        if since_sync > 4e9:  # keep the page cache small on the shared desktop: flush, then drop written pages
            pending.result(); pending = None
            os.fdatasync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); since_sync = 0
        if seen % (batch_size * 100) == 0:
            log(f"[v3-lcache] {seen}/{n} frames, {time.time() - t0:.0f} s")
    if pending is not None:
        pending.result()
    writer.shutdown()
    assert seen == n
    os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    np.save(os.path.join(out_dir, "lang_tokens.npy"), tokens)
    np.save(os.path.join(out_dir, "lang_valid.npy"), nvalid)
    os.replace(part, os.path.join(out_dir, "kv.npy"))
    base = getattr(dataset, "dataset", dataset)
    meta = {"kind": "smolvla_layer_kv", "lerobot": LEROBOT_REF, "n_frames": n, "shape": list(shape), "bytes_per_frame": bpf,
            "total_bytes": need, "dtype": "bfloat16 bits as int16", "layout": "[frame, layer, (K post-RoPE, V), token, kv_head, head_dim]",
            "n_img_tokens": n_img, "lang_slots": S, "lang_slots_mode": lang_slots, "lang_max_length": int(lm0.shape[1]), "n_layers": L, "kv_heads": H, "head_dim": D,
            "cams": list(cams), "n_cams": len(cams),
            "weights_hash": prefix_weights_hash(policy),
            "dataset": {"repo_id": getattr(base, "repo_id", None), "revision": getattr(base, "revision", None), "len": len(base)}, "limit": limit,
            "build_wall_s": round(time.time() - t0, 1), "build_gpu_s": round(gpu_s, 1), "build_write_s": round(wr["s"], 1),
            "batch_size": batch_size, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return meta


class LayerCache:
    """Main-process handle: metadata, per-row language tokens, header offset, synchronous reads ('main' mode)."""

    def __init__(self, out_dir, cold=True):
        self.dir = out_dir
        self.meta = json.load(open(os.path.join(out_dir, "meta.json")))
        self.path = os.path.join(out_dir, "kv.npy")
        mm = np.load(self.path, mmap_mode="r")
        assert list(mm.shape) == self.meta["shape"] and mm.dtype == np.int16, "kv.npy does not match meta.json"
        self.offset, self.shape = int(mm.offset), tuple(mm.shape)
        del mm
        self.bpf = self.meta["bytes_per_frame"]
        assert os.path.getsize(self.path) == self.offset + self.shape[0] * self.bpf, "kv.npy has the wrong size (truncated?)"
        self.tokens = np.load(os.path.join(out_dir, "lang_tokens.npy"))
        self.nvalid = np.load(os.path.join(out_dir, "lang_valid.npy")).astype(np.int64)
        self.S = self.tokens.shape[1]
        self.reader = RowReader(self.path, self.offset, self.shape, cold=cold)
        self.hits = 0

    def read(self, index):
        """Synchronous read of rows `index` -> int16 tensor [B, L, 2, T, H, D] (CPU)."""
        self.hits += len(index)
        return torch.stack([self.reader.row(int(i)) for i in index.detach().cpu().long()])

    def check_tokens(self, index, lt, lm):
        """The batch's task tokens must be the ones each row was built with (guards against a stale cache)."""
        idx = index.detach().long().cpu().numpy()
        assert idx.max() < self.shape[0], f"row {idx.max()} not in the cache ({self.shape[0]} frames; built with a limit?)"
        S, dev = self.S, lt.device
        nv = torch.from_numpy(self.nvalid[idx]).to(dev)
        mask = torch.arange(lt.shape[1], device=dev)[None] < nv[:, None]
        exp = torch.from_numpy(self.tokens[idx]).to(dev).long()
        ok = torch.equal(lm.bool(), mask) and torch.equal(torch.where(mask[:, :S], lt[:, :S].long(), 0), torch.where(mask[:, :S], exp, 0))
        if not ok:
            raise RuntimeError("[v3-lcache] batch language tokens differ from the tokens the cache rows were built with")


class RowReader:
    """pread of one row (one frame) per call; opened lazily per process (DataLoader workers are spawned).
    cold=True: POSIX_FADV_DONTNEED on the row after reading it, so every read comes from the NVMe (the H2 regime
    does not depend on other users' RAM use, and a 193 GB epoch does not evict their page cache; review
    fix-config3). Only whole pages inside the range are dropped (mm/fadvise.c), so a page shared with the
    neighbouring row (the .npy header shifts rows off page boundaries) may stay cached: correctness is unaffected."""

    def __init__(self, path, offset, shape, cold=True):
        self.path, self.offset, self.shape, self.cold = path, offset, tuple(shape), bool(cold)
        self.bpf = int(np.prod(self.shape[1:])) * 2
        self._fd, self._pid = None, None

    def __getstate__(self):
        return {"path": self.path, "offset": self.offset, "shape": self.shape, "bpf": self.bpf, "cold": self.cold,
                "_fd": None, "_pid": None}

    def row(self, i):
        if self._fd is None or self._pid != os.getpid():
            self._fd, self._pid = os.open(self.path, os.O_RDONLY), os.getpid()
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_RANDOM)  # rows are read in random order: no readahead
        buf = bytearray(self.bpf)
        mv, off, got = memoryview(buf), self.offset + i * self.bpf, 0
        while got < self.bpf:
            n = os.preadv(self._fd, [mv[got:]], off + got)
            assert n > 0, f"short read at row {i}"
            got += n
        if self.cold:
            os.posix_fadvise(self._fd, off, self.bpf, os.POSIX_FADV_DONTNEED)
        return torch.frombuffer(buf, dtype=torch.int16).view(self.shape[1:])


class KVDataset(torch.utils.data.Dataset):
    """Training dataset + the row's cached K/V under KV_KEY, read inside the DataLoader workers (prefetched with
    LeRobot's own prefetch_factor/num_workers). All other attributes are the wrapped dataset's. __getitems__ is
    forwarded: PyTorch's fetcher uses it when present (torch/utils/data/_utils/fetch.py 51-52), and LeRobotDataset
    implements it as one batched Arrow gather (lerobot_dataset.py 620-621 -> dataset_reader.get_items), so config 3
    fetches its items through the same batched path as config 2 (review fix-config3)."""

    def __init__(self, inner, cache_dir, cold=True):
        mm = np.load(os.path.join(cache_dir, "kv.npy"), mmap_mode="r")
        self.inner, self.n = inner, mm.shape[0]
        self.reader = RowReader(os.path.join(cache_dir, "kv.npy"), int(mm.offset), mm.shape, cold=cold)
        del mm

    def __len__(self):
        return len(self.inner)

    def _add(self, item):
        r = int(item["index"])
        assert r < self.n, f"row {r} not in the layer cache ({self.n} frames)"
        item[KV_KEY] = self.reader.row(r)
        return item

    def __getitem__(self, i):
        return self._add(self.inner[i])

    def __getitems__(self, indices):
        get = getattr(type(self.inner), "__getitems__", None)
        items = get(self.inner, indices) if get is not None else [self.inner[i] for i in indices]
        return [self._add(it) for it in items]

    def __getattr__(self, name):  # meta, episodes, absolute_to_relative_idx, ... (make_dataloaders)
        if name in ("inner", "reader", "n") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.inner, name)


class _PrefixKV:
    """Duck-typed stand-in for the DynamicCache that forward_attn_layer updates (smolvlm_with_expert.py 276-289):
    returns [cached image+language K/V ; the live state + action K/V], i.e. the uncached key order."""

    def __init__(self, k, v):
        self.k, self.v = k.transpose(1, 2), v.transpose(1, 2)  # [B, S, H, D] -> [B, H, S, D]

    def update(self, k, v, layer_idx):
        return torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)


def _cross_attn_layer_cached(vwe, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, batch_size, head_dim, k_pre, v_pre):
    """forward_cross_attn_layer (smolvlm_with_expert.py 298-402) with the prefix branch (317-342) restricted to the
    state rows: the image/language rows of its query are not needed and their K/V come from the cache."""
    attention_interface = vwe.get_attention_interface()
    att_outputs = []
    n_q = inputs_embeds[0].shape[1]  # 1 (state)
    P = k_pre.shape[1]
    position_id, expert_position_id = position_ids[:, :n_q], position_ids[:, n_q:]        # 320
    prefix_attention_mask = attention_mask[:, :n_q, : P + n_q]                             # 321 (state rows)
    layer = model_layers[0][layer_idx]                                                     # 323
    hidden_states = layer.input_layernorm(inputs_embeds[0])                                # 325
    input_shape = hidden_states.shape[:-1]                                                 # 327
    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)                            # 328
    hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)            # 330
    query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)                 # 331
    key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)                   # 332
    value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)                # 333
    query_states = apply_rope(query_state, position_id)                                    # 336
    key_states = apply_rope(key_state, position_id)                                        # 337
    key_states = torch.cat([k_pre, key_states], dim=1)      # uncached key rows = [image+language ; state]
    value_states = torch.cat([v_pre, value_states], dim=1)
    att_output = attention_interface(prefix_attention_mask, batch_size, head_dim, query_states, key_states, value_states)  # 339-341
    att_outputs.append(att_output)
    expert_layer = model_layers[1][layer_idx]                                              # 355
    if expert_layer is not None:
        expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])              # 357
        expert_input_shape = expert_hidden_states.shape[:-1]
        expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)
        expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
        expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)
        _key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).reshape(*key_states.shape[:2], -1)  # 366
        expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(*_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim)
        _value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).reshape(*value_states.shape[:2], -1)  # 373
        expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(*_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim)
        expert_position_id = expert_position_id - torch.min(expert_position_id, dim=1, keepdim=True).values  # 380-382
        expert_attention_mask = attention_mask[:, -inputs_embeds[1].shape[1]:, : expert_key_states.shape[1]]  # 383-385
        expert_query_states = apply_rope(expert_query_state, expert_position_id)          # 387
        att_output = attention_interface(expert_attention_mask, batch_size, head_dim, expert_query_states,
                                         expert_key_states, expert_value_states)            # 389-396
        att_outputs.append(att_output)
    else:
        att_outputs.append(None)
    return att_outputs


def forward_cached(vwe, kv, state_emb, suffix_embs, attention_mask, position_ids):
    """SmolVLMWithExpertModel.forward (smolvlm_with_expert.py 418-523) for inputs_embeds = [state token, suffix]
    with the image+language K/V of every layer taken from `kv` [B, L, 2, P, H, D]. attention_mask / position_ids are
    the uncached ones restricted to the state and suffix rows. Returns the expert output after the final norm."""
    models = [vwe.get_vlm_model().text_model, vwe.lm_expert]                              # 432
    model_layers = vwe.get_model_layers(models)                                            # 433
    inputs_embeds = [state_emb, suffix_embs]
    batch_size = suffix_embs.shape[0]
    head_dim = vwe.vlm.config.text_config.head_dim                                         # 451
    for layer_idx in range(vwe.num_vlm_layers):                                            # 452
        k_pre, v_pre = kv[:, layer_idx, 0], kv[:, layer_idx, 1]
        if "cross" not in vwe.attention_mode or (vwe.self_attn_every_n_layers > 0 and layer_idx % vwe.self_attn_every_n_layers == 0):
            # joint self-attention layer: LeRobot's own forward_attn_layer; its cache update returns [prefix ; live]
            att_outputs, _ = vwe.forward_attn_layer(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                                                    batch_size, head_dim, use_cache=True, past_key_values=_PrefixKV(k_pre, v_pre))
        else:
            att_outputs = _cross_attn_layer_cached(vwe, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                                                   batch_size, head_dim, k_pre, v_pre)
        outputs_embeds = []                                                                # 481-513, verbatim
        start = 0
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            att_output = att_outputs[i] if i < len(att_outputs) else att_outputs[0]
            if hidden_states is not None:
                if layer is None:
                    outputs_embeds.append(hidden_states)
                    continue
                end = start + hidden_states.shape[1]
                if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                    att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                att_out = att_output[:, start:end]
                out_emb = layer.self_attn.o_proj(att_out)
                out_emb += hidden_states
                after_first_residual = out_emb.clone()
                out_emb = layer.post_attention_layernorm(out_emb)
                out_emb = layer.mlp(out_emb)
                out_emb += after_first_residual
                outputs_embeds.append(out_emb)
                start = end if len(att_outputs) == 1 else 0
            else:
                outputs_embeds.append(None)
        inputs_embeds = outputs_embeds
    return models[1].norm(inputs_embeds[1])  # 516-522 (the prefix stream's final norm is discarded by the caller)


def _fit(kv, P):
    """[B, L, 2, T, H, D] -> [B, L, 2, P, H, D]: zero K/V for the language pad slots beyond the stored S (masked keys)."""
    T = kv.shape[3]
    assert T <= P, f"cache holds {T} prefix tokens, batch prefix has {P}"
    if T == P:
        return kv
    out = kv.new_zeros(*kv.shape[:3], P, *kv.shape[4:])
    out[:, :, :, :T] = kv
    return out


def install_layer_cache(policy, cache: LayerCache, cams):
    """Training forward with the layer cache when the batch carries 'index' (and, in worker mode, KV_KEY).
    Patches (instance attributes only, so checkpoints and inference are unchanged): policy.forward (fetch rows,
    check tokens), policy.prepare_images and embed_image (cheap stand-ins: no image work), policy.model.forward
    (VLAFlowMatching.forward, modeling_smolvla.py 741-774, with forward_cached instead of the 16-layer prefix)."""
    check_recipe(policy)
    assert cache.meta["weights_hash"] == prefix_weights_hash(policy), "layer cache was built with different VLM weights"
    m, vwe = policy.model, _vwe(policy)
    hidden = vwe.config.text_config.hidden_size
    n_tok = cache.meta["n_img_tokens"] // len(cams)
    assert n_tok * len(cams) == cache.meta["n_img_tokens"]
    orig_forward, orig_prep, orig_embed, orig_mforward = policy.forward, policy.prepare_images, vwe.embed_image, m.forward
    st = {"enabled": True, "kv": None, "calls": 0, "read_s": 0.0, "h2d_s": 0.0, "tok_s": 0.0, "mode": None}
    img_keys = [k for k in policy.config.image_features]

    def embed_image(image):
        if st["kv"] is None:
            return orig_embed(image)
        # placeholder image tokens: embed_prefix only needs their count; the cached K/V replace their effect
        return torch.zeros(image.shape[0], n_tok, hidden, dtype=vwe.get_vlm_model().vision_model.dtype, device=image.device)

    def prepare_images(batch):
        if st["kv"] is None:
            return orig_prep(batch)
        present = [k for k in img_keys if k in batch]
        assert len(present) == len(cams), f"batch cameras {present} != cache cameras {cams}"
        assert not any(f"{k}_padding_mask" in batch for k in present), "image padding masks are not supported"
        b, dev = batch["index"].shape[0], batch[OBS_LANGUAGE_TOKENS].device
        return [torch.empty(b, 1, device=dev) for _ in present], [torch.ones(b, dtype=torch.bool, device=dev) for _ in present]

    def model_forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
        kv = st["kv"]
        if kv is None:
            return orig_mforward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        if noise is None:                                                                  # 745-749: same RNG use
            noise = m.sample_noise(actions.shape, actions.device)
        if time is None:
            time = m.sample_time(actions.shape[0], actions.device)
        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)  # 751
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)  # 752-754
        suffix_embs, suffix_pad_masks, suffix_att_masks = m.embed_suffix(x_t, time)       # 755
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)                # 757
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)                # 758
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)                            # 760
        position_ids = torch.cumsum(pad_masks, dim=1) - 1                                 # 761
        P = prefix_embs.shape[1] - 1  # state token = last prefix token (prefix_length <= 0)
        if st["calls"] == 0:
            assert P == cache.meta["n_img_tokens"] + lang_tokens.shape[1]
            assert bool((prefix_att_masks[:, :P] == 0).all()) and bool((prefix_att_masks[:, P] == 1).all())
        # prefix_embs[:, P:] is state_proj(state) after the dtype promotion of the concatenation (683), as uncached
        suffix_out = forward_cached(vwe, _fit(kv, P), prefix_embs[:, P:], suffix_embs, att_2d_masks[:, P:], position_ids[:, P:])
        suffix_out = suffix_out[:, -m.config.chunk_size:]                                 # 769
        suffix_out = suffix_out.to(dtype=torch.float32)                                   # 771
        v_t = m.action_out_proj(suffix_out)                                               # 772
        return F.mse_loss(u_t, v_t, reduction="none")                                     # 773

    def forward(batch, *args, **kwargs):
        if not st["enabled"] or "index" not in batch:
            return orig_forward(batch, *args, **kwargs)
        t0 = time.perf_counter()
        dev = batch[OBS_LANGUAGE_TOKENS].device
        if KV_KEY in batch:  # worker mode: rows read and prefetched by the DataLoader workers
            kv, st["mode"] = batch[KV_KEY], "worker"
        else:                # main mode: synchronous read here
            kv, st["mode"] = cache.read(batch["index"]), "main"
            st["read_s"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        if kv.device != dev:  # main mode only: in worker mode accelerate already moved the rows (timed by the launcher)
            kv = kv.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else kv.to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)  # so h2d_s is the copy, not its enqueue
        if kv.dtype == torch.int16:
            kv = kv.view(torch.bfloat16)
        t2 = time.perf_counter()
        st["h2d_s"] += t2 - t1
        cache.check_tokens(batch["index"], batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK])
        st["tok_s"] += time.perf_counter() - t2  # stale-cache guard cost, reported (review fix-config3)
        st["kv"] = kv
        b = {k: v for k, v in batch.items() if k != KV_KEY}
        try:
            return orig_forward(b, *args, **kwargs)
        finally:
            st["kv"] = None
            st["calls"] += 1

    policy.forward = forward
    policy.prepare_images = prepare_images
    vwe.embed_image = embed_image
    m.forward = model_forward
    return st


@torch.no_grad()
def spot_check(policy, dataset, preprocess, cache: LayerCache, rows=None):
    """Recompute a few rows with the live prefill and compare with the stored K/V (integrity check at install)."""
    from torch.utils.data._utils.collate import default_collate
    n = cache.shape[0]
    rows = rows or sorted({0, n // 3, (2 * n) // 3, n - 1})
    kv, n_img, lt, lm = prefix_kv(policy, preprocess(default_collate([dataset[i] for i in rows])))
    stored = cache.read(torch.tensor(rows)).to(kv.device).view(torch.bfloat16)
    T = stored.shape[3]
    valid = torch.cat([torch.ones(len(rows), n_img, dtype=torch.bool, device=kv.device),
                       torch.arange(T - n_img, device=kv.device)[None] < lm.sum(1)[:, None]], 1)
    a = kv[:, :, :, :T][valid[:, None, None, :, None, None].expand_as(stored)].float()
    b = stored[valid[:, None, None, :, None, None].expand_as(stored)].float()
    rel = float((a - b).norm() / (a.norm() + 1e-12))
    out = {"rows": rows, "rel_l2": rel, "max_abs": float((a - b).abs().max()), "bit_identical_frac": float((a == b).float().mean())}
    cache.check_tokens(torch.tensor(rows), lt, lm)
    assert rel < 2e-2, f"[v3-lcache] spot check failed: stored K/V differ from a live prefill (rel L2 {rel:.3g})"
    return out


def equivalence_report(policy, batch, switch, cache: LayerCache):
    """Same batch, same noise and time: loss and every trainable gradient, uncached vs cached, plus noise floors
    (repeat; the uncached forward run one sample at a time, i.e. same math with different GEMM shapes) and a direct
    comparison of the cached K/V with the K/V the uncached training forward computes (hooks on the VLM k/v_proj)."""
    pol = getattr(policy, "module", policy)
    a = batch["action"]
    dev, B = a.device, a.shape[0]
    torch.manual_seed(0)
    noise = torch.randn(B, pol.config.chunk_size, pol.config.max_action_dim, device=dev)
    tm = torch.rand(B, device=dev) * 0.999 + 0.001
    vwe = _vwe(pol)
    layers = vwe.get_vlm_model().text_model.layers
    live = {}

    def hook(i, kind):
        def f(mod, inp, out):
            live[(i, kind)] = out.detach()
        return f

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def slice_batch(i):
        return {k: (v[i:i + 1] if (torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == B) else
                    (v[i:i + 1] if isinstance(v, list) and len(v) == B else v)) for k, v in batch.items()}

    out = {}
    for mode in ["uncached", "uncached_repeat", "uncached_per_sample", "cached", "cached_repeat"]:
        switch["enabled"] = mode.startswith("cached")
        handles = []
        if mode == "uncached":
            handles = [layers[i].self_attn.k_proj.register_forward_hook(hook(i, "k")) for i in range(len(layers))]
            handles += [layers[i].self_attn.v_proj.register_forward_hook(hook(i, "v")) for i in range(len(layers))]
        pol.zero_grad(set_to_none=True)
        sync(); t0 = time.perf_counter()
        if mode == "uncached_per_sample":
            pad = batch.get("action_is_pad")
            A = pol.config.action_feature.shape[0]
            nv = [((~pad[i]).sum() * A).clamp_min(1).float() if pad is not None else torch.tensor(1.0, device=dev) for i in range(B)]
            tot = sum(nv) if pad is not None else torch.tensor(float(B), device=dev)
            loss_v = 0.0
            for i in range(B):
                li, _ = pol.forward(slice_batch(i), noise=noise[i:i + 1].clone(), time=tm[i:i + 1].clone(), reduction="none")
                w = (nv[i] / tot) if pad is not None else 1.0 / B
                (li.sum() * w).backward()
                loss_v += float(li.detach().sum() * w)
        else:
            loss, _ = pol.forward(dict(batch), noise=noise.clone(), time=tm.clone())
            loss.backward()
            loss_v = loss.detach().float().item()
        sync()
        for h in handles:
            h.remove()
        out[mode] = {"loss": loss_v, "s": round(time.perf_counter() - t0, 3),
                     "grads": {n: p.grad.detach().float().clone() for n, p in pol.named_parameters() if p.requires_grad and p.grad is not None}}
    switch["enabled"] = True

    def cmp(m1, m2):
        g1, g2 = out[m1]["grads"], out[m2]["grads"]
        assert g1.keys() == g2.keys(), (sorted(set(g1) ^ set(g2)))[:5]
        per = {n: float((g1[n] - g2[n]).abs().max() / (g1[n].abs().max() + 1e-12)) for n in g1}
        tot = torch.sqrt(sum((g.double() ** 2).sum() for g in g1.values()))
        dif = torch.sqrt(sum(((g1[n] - g2[n]).double() ** 2).sum() for n in g1))
        return {"loss_abs_diff": abs(out[m1]["loss"] - out[m2]["loss"]), "grad_global_rel_l2": float(dif / tot),
                "grad_worst_tensor_rel_max": max(per.values()), "grad_worst_tensor": max(per, key=per.get),
                "bit_identical_tensors": sum(1 for n in g1 if torch.equal(g1[n], g2[n])), "n_tensors": len(g1)}

    # cached K/V vs the uncached training forward's own K/V (pre-RoPE K from k_proj -> LeRobot's apply_rope)
    lm = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
    n_img = cache.meta["n_img_tokens"]
    stored = cache.read(batch["index"]).to(dev).view(torch.bfloat16)  # [B, L, 2, T, H, D]
    T, H, D = stored.shape[3:]
    pad = torch.cat([torch.ones(B, n_img, dtype=torch.bool, device=dev), lm, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
    pos = (torch.cumsum(pad, 1) - 1)[:, :T]
    valid = torch.cat([torch.ones(B, n_img, dtype=torch.bool, device=dev), lm[:, :T - n_img]], 1)
    kvc = {"per_layer": []}
    for i in range(len(layers)):
        k_live = apply_rope(live[(i, "k")].view(B, -1, H, D)[:, :T], pos)
        v_live = live[(i, "v")].view(B, -1, H, D)[:, :T]
        row = {}
        for name, x, y in (("k", k_live, stored[:, i, 0]), ("v", v_live, stored[:, i, 1])):
            xv, yv = x[valid].float(), y[valid].float()
            row[name] = {"rel_l2": float((xv - yv).norm() / (xv.norm() + 1e-12)), "bit_identical_frac": float((xv == yv).float().mean())}
        kvc["per_layer"].append(row)
    kvc["worst_rel_l2"] = max(max(r["k"]["rel_l2"], r["v"]["rel_l2"]) for r in kvc["per_layer"])
    kvc["min_bit_identical_frac"] = min(min(r["k"]["bit_identical_frac"], r["v"]["bit_identical_frac"]) for r in kvc["per_layer"])
    worker_rows = None
    if KV_KEY in batch:  # the rows delivered by the DataLoader workers are the rows of the batch's 'index'
        worker_rows = bool(torch.equal(batch[KV_KEY].to(dev).view(torch.int16), stored.view(torch.int16)))
    rep = {"batch_size": B, "device": str(dev), "losses": {m: out[m]["loss"] for m in out}, "seconds_fwd_bwd": {m: out[m]["s"] for m in out},
           "cached_vs_uncached": cmp("uncached", "cached"), "cached_repeat": cmp("cached", "cached_repeat"),
           "noise_floor_repeat": cmp("uncached", "uncached_repeat"),
           "noise_floor_per_sample": cmp("uncached", "uncached_per_sample"),
           "kv_vs_uncached_forward": kvc, "worker_rows_match": worker_rows, "cache_meta": cache.meta}
    c, f = rep["cached_vs_uncached"]["grad_global_rel_l2"], rep["noise_floor_per_sample"]["grad_global_rel_l2"]
    rep["verdict"] = {"cached_rel_l2": c, "noise_floor_rel_l2": f, "within_2x_noise_floor": bool(c <= 2 * max(f, 1e-9)),
                      "within_bf16_abs_tol_1e-2": bool(c < 1e-2), "kv_worst_rel_l2": kvc["worst_rel_l2"]}
    return rep
