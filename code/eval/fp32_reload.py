"""v3 · Whole-policy fp32 reload with a bit-exact check (pure torch; no LeRobot import).

Used by eval_fp32_expert.py when V3_EVAL_ALL_FP32=1 (config 7: the whole policy was trained and saved in fp32).
LeRobot's loader builds SmolVLA's VLM and action expert in bf16 and copies the fp32 checkpoint into them, so
every value passes through bf16. Here the caller first casts the whole policy to float32 (Module.float()), then:
  reload_and_check(module, file_sd)
    - strict key match: no file key may be unknown to the module; every key of module.state_dict()
      (parameters + persistent buffers) must be in the file, except a tied alias of a key that is in the file
      (safetensors.save_model drops such duplicates; the alias shares storage with the loaded tensor);
    - every floating tensor in the file must be float32 (config 7 saves everything F32);
    - loads the file into the module (load_state_dict), then checks EVERY file tensor (and every alias) against
      the live tensor BIT-exactly (integer view, so -0.0 != +0.0 and NaN payloads count) and that it is float32;
    - lists any parameter or floating buffer (persistent or not) of the module that is not float32.
  Returns a JSON-able report with "ok"; the caller writes it, then asserts.
  install_forward_probe(module, ...)  forward hooks on every leaf module that owns floating parameters: on its
    FIRST call each one checks that autocast is off and that every floating input and output is float32, then
    removes itself. A violation raises at once (the eval fails instead of silently computing in bf16).
  batch_dtype_report(batch, keys)  dtypes of the floating tensors the policy receives (after LeRobot's preprocessor);
    only the policy's input features (keys) decide "ok" (fixer 2026-11-30, review: an unused float64 key must not
    fail a 500-episode run).
  precision_context(module)  TF32 flags + attention implementations, recorded at the first forward.
Unit tests: test_fp32_reload.py (CPU only).
"""
import json, os

import torch

_INT_VIEW = {torch.float32: torch.int32, torch.float64: torch.int64, torch.float16: torch.int16,
             torch.bfloat16: torch.int16}


def bits_equal(a, b):
    """True iff a and b have the same dtype, shape and bit pattern (floating tensors compared as integers)."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if a.device != b.device:
        a, b = a.cpu(), b.cpu()
    if a.dtype in _INT_VIEW:
        return torch.equal(a.view(_INT_VIEW[a.dtype]), b.view(_INT_VIEW[b.dtype]))
    return torch.equal(a, b)


def dtype_census(module):
    """{dtype: numel} over the module's (deduplicated) parameters."""
    out = {}
    for _, p in module.named_parameters():
        k = str(p.dtype).replace("torch.", "")
        out[k] = out.get(k, 0) + p.numel()
    return out


def load_safetensors(path):
    from safetensors.torch import load_file
    return load_file(path)


def _skey(t):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)


@torch.no_grad()
def reload_and_check(module, file_sd, max_list=20):
    """Load file_sd (name -> tensor, as saved) into an already fp32-cast module and check it bit-exactly."""
    live = module.state_dict(keep_vars=True)
    file_keys, live_keys = set(file_sd), set(live)
    unexpected = sorted(file_keys - live_keys)
    missing = sorted(live_keys - file_keys)
    by_storage = {_skey(live[k]): k for k in file_keys & live_keys}
    aliased = {k: by_storage[_skey(live[k])] for k in missing if _skey(live[k]) in by_storage}
    missing = [k for k in missing if k not in aliased]
    file_non_fp32 = sorted(k for k, t in file_sd.items() if t.is_floating_point() and t.dtype != torch.float32)
    rep = {"file_tensors": len(file_sd), "file_numel": int(sum(t.numel() for t in file_sd.values())),
           "file_non_fp32_float_tensors": len(file_non_fp32), "file_non_fp32_examples": file_non_fp32[:max_list],
           "unexpected_keys": len(unexpected), "unexpected_examples": unexpected[:max_list],
           "missing_keys": len(missing), "missing_examples": missing[:max_list],
           "tied_aliases": len(aliased), "tied_alias_examples": dict(list(aliased.items())[:max_list])}
    loaded = False
    if not unexpected and not missing:
        res = module.load_state_dict(file_sd, strict=False)
        if list(res.unexpected_keys):  # explicit raises, not `assert` (stripped under python -O)
            raise RuntimeError(f"load_state_dict unexpected: {list(res.unexpected_keys)[:5]}")
        if not set(res.missing_keys) <= set(aliased):
            raise RuntimeError(f"load_state_dict missing: {sorted(set(res.missing_keys) - set(aliased))[:5]}")
        loaded = True
    live = module.state_dict(keep_vars=True)
    buffer_names = {n for n, _ in module.named_buffers()}
    checked = mism = not_fp32 = 0
    mism_ex, not_fp32_ex = [], []
    pairs = [(k, k) for k in file_keys & live_keys] + list(aliased.items())
    for lk, fk in sorted(pairs):
        v, t = live[lk].detach(), file_sd[fk]
        checked += 1
        if t.is_floating_point() and v.dtype != torch.float32:
            not_fp32 += 1; not_fp32_ex.append(f"{lk}:{v.dtype}")
        if not bits_equal(v, t):
            mism += 1; mism_ex.append(lk)
    params_non_fp32 = [f"{n}:{p.dtype}" for n, p in module.named_parameters() if p.dtype != torch.float32]
    bufs_non_fp32 = [f"{n}:{b.dtype}" for n, b in module.named_buffers() if b.is_floating_point() and b.dtype != torch.float32]
    n_params = sum(1 for _ in module.named_parameters())
    rep.update({
        "loaded": loaded, "tensors_checked": checked, "bit_mismatches": mism, "mismatch_examples": mism_ex[:max_list],
        "checked_not_fp32": not_fp32, "checked_not_fp32_examples": not_fp32_ex[:max_list],
        "persistent_buffers_in_file": len(buffer_names & file_keys),
        "params": n_params, "param_numel": int(sum(p.numel() for _, p in module.named_parameters())),
        "params_non_fp32": len(params_non_fp32), "params_non_fp32_examples": params_non_fp32[:max_list],
        "float_buffers_non_fp32": len(bufs_non_fp32), "float_buffers_non_fp32_examples": bufs_non_fp32[:max_list],
    })
    rep["ok"] = bool(loaded and checked == len(pairs) and checked > 0 and mism == 0 and not_fp32 == 0
                     and not params_non_fp32 and not bufs_non_fp32 and not file_non_fp32
                     and not unexpected and not missing)
    return rep


def _autocast_on(device_type):
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:  # older torch: no device argument (CUDA only)
        return bool(torch.is_autocast_enabled()) if device_type == "cuda" else False


def _floats(x, out):
    if isinstance(x, torch.Tensor):
        if x.is_floating_point():
            out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _floats(y, out)
    elif isinstance(x, dict):
        for y in x.values():
            _floats(y, out)
    return out


def install_forward_probe(module, state):
    """Hook every leaf module that owns floating parameters; each checks its first call, then unhooks itself.
    `state` (a dict) collects: hooked, fired (names), violations. A violation raises AssertionError at once."""
    state.setdefault("hooked", 0); state.setdefault("fired", []); state.setdefault("violations", [])
    handles = {}

    def make(name):
        def hook(mod, inputs, output):
            handles.pop(name).remove()
            state["fired"].append(name)
            bad = []
            for dev in ("cuda", "cpu"):
                if _autocast_on(dev):
                    bad.append(f"autocast enabled ({dev})")
            for kind, xs in (("input", _floats(inputs, [])), ("output", _floats(output, []))):
                for x in xs:
                    if x.dtype != torch.float32:
                        bad.append(f"{kind} {x.dtype}")
            if bad:
                state["violations"].append({"module": name, "type": type(mod).__name__, "problems": sorted(set(bad))})
                raise AssertionError(f"[v3-fp32all] forward of {name} ({type(mod).__name__}) not fp32: {sorted(set(bad))}")
        return hook

    for name, m in module.named_modules():
        if any(p.is_floating_point() for p in m.parameters(recurse=False)):
            handles[name] = m.register_forward_hook(make(name))
    state["hooked"] = len(handles)
    return handles


def forward_probe_report(state, required=()):
    """Summary of a probe after the first policy call; ok needs no violation and a fired module per `required`."""
    fired = state.get("fired", [])
    miss = [r for r in required if not any(r in n for n in fired)]
    return {"hooked": state.get("hooked", 0), "fired": len(fired), "violations": state.get("violations", []),
            "required_not_fired": miss, "ok": bool(fired) and not state.get("violations") and not miss}


def batch_dtype_report(batch, keys=None):
    """{key: dtype} of the floating tensors in a batch dict and whether the ones the policy reads are float32.
    keys: the policy's input feature names (config.input_features); only those decide "ok" (a floating key the
    model never reads cannot change its arithmetic, and the forward probe covers every module input anyway).
    If keys is empty or none of them is in the batch, every floating key decides (never a vacuous pass)."""
    d = {}
    for k, v in (batch.items() if isinstance(batch, dict) else []):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            d[str(k)] = str(v.dtype).replace("torch.", "")
    used = sorted(k for k in d if keys and k in set(keys))
    decide = used if used else sorted(d)
    return {"float_inputs": d, "checked_keys": decide, "keys_from_input_features": bool(used),
            "ignored_non_fp32": sorted(k for k in d if k not in decide and d[k] != "float32"),
            "ok": all(d[k] == "float32" for k in decide)}


def precision_context(module):
    """What "fp32" means for this run: fp32 storage and activations; matmuls/convs in TF32 when these flags are on
    (as in training, LeRobot's default); attention kernels as chosen by transformers (_attn_implementation)."""
    attn = {}
    for _, m in module.named_modules():
        impl = getattr(getattr(m, "config", None), "_attn_implementation", None)
        if isinstance(impl, str):
            attn.setdefault(type(m).__name__, impl)
    tf32_mm, tf32_cudnn = bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32)
    return {"tf32_matmul": tf32_mm, "tf32_cudnn": tf32_cudnn,
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "attn_implementation": attn,
            "meaning": ("fp32 weights and activations, TF32 matmuls/convs (as trained)" if (tf32_mm or tf32_cudnn)
                        else "fp32 weights and activations, IEEE fp32 matmuls/convs")}


def write_json_atomic(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
