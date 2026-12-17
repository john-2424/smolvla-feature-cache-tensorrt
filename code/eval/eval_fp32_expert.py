"""v3 · Secondary evaluation for configs 4 and 6: run lerobot-eval with the trained weights kept in FP32.

Why: LeRobot's loader builds the action expert in bf16 and copies the checkpoint into it, so a model
trained with an fp32 expert (configs 4/6) is silently rounded to bf16 at evaluation (measured in the
smoke tests, 2026-11-27). The PRIMARY evaluation keeps that behaviour (the same for every config); this
SECONDARY one asks whether the deploy-time rounding costs success.

What it does: wraps `make_policy` inside lerobot-eval. After LeRobot has built and loaded the policy, it
casts the action expert (and, for a PEFT checkpoint, the trained modules_to_save copy and LoRA weights)
to float32 and loads the checkpoint's tensors AGAIN into the fp32 modules, so no value passes through bf16.
It then checks bit-exactness: every trainable tensor in the model must equal the file's tensor exactly.
Everything else is lerobot-eval, unchanged (same arguments).
Usage: python eval_fp32_expert.py <lerobot-eval arguments...>

--- added 2026-11-30 (config 7; both opt-in: with neither variable set, the behaviour above is unchanged) ---
V3_EVAL_ALL_FP32=1  WHOLE-policy mode for a full (non-PEFT) checkpoint trained and saved entirely in fp32 (config 7):
    after make_policy, policy.float() (vision tower, connector, VLM text layers, expert, projections, float buffers),
    then ALL tensors of model.safetensors are loaded again with strict key matching, and every parameter and
    persistent buffer in the file must equal the file's tensor bit-exactly and be float32 (fp32_reload.py; any
    non-fp32 parameter or float buffer left = failure). Refuses use_amp=True (LeRobot's eval would autocast).
    A forward probe then checks, on the first policy call, that the policy's floating inputs and the inputs and
    outputs of every leaf module with weights are float32 and that autocast is off (raises otherwise). Matmuls
    stay TF32 if LeRobot enables it (recorded in the report), as in training.
    V3_FP32_REPORT=<path>    JSON report (load check, batch dtypes, forward probe, "all_ok") written there
    V3_EXPECT_PARAM_NUMEL=N  recorded against the model's parameter count (informational; never fails the run)
    V3_RUN_ID=<id>           written into the report; the chain accepts only a report carrying its own launch's id
                             (an existing V3_FP32_REPORT file is deleted at import, before anything else runs)
    Batch check: only the policy's input features (config.input_features) must be float32. "fp32" here means fp32
    weights and activations with TF32 matmuls/convs when LeRobot enables them (as trained); the flags and the
    attention implementation at the first forward are in the report ("precision").
V3_EGL_INDEX=<i>   run lerobot_eval through egl_pinned_eval.py (EGL rendering pinned to the CUDA GPU and checked
    with nvidia-smi; V3_RENDER_GPU as there), with this wrapper's make_policy installed in LeRobot's modules so the
    re-executed lerobot_eval module uses it (exit 4 if it never did). Needed on the 5080:
    without it lerobot_eval renders on EGL index int(CUDA_VISIBLE_DEVICES) = the display GPU.
"""
import json, os, sys

if os.environ.get("V3_EGL_INDEX"):  # before any LeRobot/robosuite import (the rule of egl_pinned_eval.py)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)

import torch
from safetensors.torch import load_file

import lerobot.scripts.lerobot_eval as E

_orig = E.make_policy


def make_policy_fp32(*args, **kwargs):
    policy = _orig(*args, **kwargs)
    cfg = kwargs.get("cfg", args[0] if args else None)
    d = str(cfg.pretrained_path)
    is_peft = os.path.exists(os.path.join(d, "adapter_model.safetensors"))
    base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
    base.model.vlm_with_expert.lm_expert.float()  # the original module (and, under PEFT, its wrapper's copies)
    for n, p in policy.named_parameters():
        if p.dtype != torch.float32 and ("lora_" in n or "modules_to_save" in n or "lm_expert" in n):
            p.data = p.data.float()
    if is_peft:
        from peft import set_peft_model_state_dict
        sd = load_file(os.path.join(d, "adapter_model.safetensors"))
        res = set_peft_model_state_dict(policy, sd)
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        # exactness: map saved keys to live parameters (PEFT strips the adapter name when saving)
        live = {}
        for n, p in policy.named_parameters():
            k = n.replace(".modules_to_save.default", "").replace(".default", "")
            live[k] = p
    else:
        sd = load_file(os.path.join(d, "model.safetensors"))
        missing, unexpected = base.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        live = dict(base.named_parameters())
    checked = mism = 0
    for k, t in sd.items():
        if t.dtype != torch.float32 or k not in live:
            continue
        checked += 1
        if not torch.equal(live[k].detach().cpu(), t):
            mism += 1
    dt = {}
    for n, p in policy.named_parameters():
        g = "lora" if "lora_" in n else ("expert_trained_copy" if "modules_to_save" in n else ("expert" if "lm_expert" in n else "other"))
        dt.setdefault(f"{g}:{str(p.dtype).replace('torch.', '')}", 0)
        dt[f"{g}:{str(p.dtype).replace('torch.', '')}"] += p.numel()
    rep = {"checkpoint": d, "peft": is_peft, "fp32_file_tensors_checked": checked, "mismatches": mism, "dtype_numel": dt}
    print("[v3-fp32-eval] " + json.dumps(rep), flush=True)
    assert checked > 0 and mism == 0, "fp32 reload is not bit-exact"
    return policy


ALL_FP32 = os.environ.get("V3_EVAL_ALL_FP32") == "1"
_REPORT = {"run_id": os.environ.get("V3_RUN_ID")}  # the chain checks that the report is from ITS launch
if ALL_FP32 and os.environ.get("V3_FP32_REPORT"):  # a report left by an earlier run must never validate this one
    try:
        os.remove(os.environ["V3_FP32_REPORT"])
    except FileNotFoundError:
        pass


def _write_report():
    p = os.environ.get("V3_FP32_REPORT")
    if p:
        import fp32_reload as R
        _REPORT["all_ok"] = (bool(_REPORT.get("load", {}).get("ok")) and bool(_REPORT.get("batch", {}).get("ok"))
                             and bool(_REPORT.get("forward_probe", {}).get("ok")))
        R.write_json_atomic(p, _REPORT)


def _fail(msg):  # explicit raise, not `assert` (stripped under python -O)
    raise RuntimeError(msg)


def make_policy_all_fp32(*args, **kwargs):
    """Config 7: the whole policy in float32, reloaded bit-exactly from model.safetensors (see the docstring)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fp32_reload as R
    policy = _orig(*args, **kwargs)
    cfg = kwargs.get("cfg", args[0] if args else None)
    d = str(cfg.pretrained_path)
    if os.path.exists(os.path.join(d, "adapter_model.safetensors")):
        _fail("V3_EVAL_ALL_FP32=1 is for full checkpoints (config 7), not PEFT adapters")
    if getattr(cfg, "use_amp", False):
        _fail("use_amp=True would autocast the forward; whole-fp32 eval refuses it")
    before = R.dtype_census(policy)
    policy.float()  # the whole policy: VLM (vision, connector, text), expert, projections, floating buffers
    rep = R.reload_and_check(policy, R.load_safetensors(os.path.join(d, "model.safetensors")))
    exp = os.environ.get("V3_EXPECT_PARAM_NUMEL")
    rep.update({"checkpoint": d, "mode": "all_fp32", "dtype_numel_before_cast": before,
                "dtype_numel_after": R.dtype_census(policy),
                "expect_param_numel": int(exp) if exp else None,
                "param_numel_matches_expected": (rep["param_numel"] == int(exp)) if exp else None,
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "use_amp": bool(getattr(cfg, "use_amp", False)),
                "device": str(next(policy.parameters()).device)})
    _REPORT["load"] = rep
    print("[v3-fp32all] " + json.dumps({k: v for k, v in rep.items() if not k.endswith("_examples")}), flush=True)
    _write_report()
    if not rep["ok"]:
        _fail("whole-fp32 reload is not bit-exact / not all float32: " + json.dumps(rep)[:2000])
    probe = {}
    R.install_forward_probe(policy, probe)
    required = ("vision_model", "text_model", "lm_expert", "action_out_proj")
    feats = list(getattr(getattr(policy, "config", None), "input_features", None) or {})
    done = {"v": False}

    def wrap(fn):
        def first_call(*a, **k):  # the batch may come positionally or as a keyword
            if done["v"]:
                return fn(*a, **k)
            done["v"] = True
            batch = a[0] if a else k.get("batch", next((v for v in k.values() if isinstance(v, dict)), None))
            _REPORT["batch"] = R.batch_dtype_report(batch, feats)
            _REPORT["precision"] = R.precision_context(policy)  # flags as they are at the first forward
            if not _REPORT["batch"]["ok"]:
                _write_report()
                raise AssertionError(f"[v3-fp32all] policy input not float32: {_REPORT['batch']}")
            try:
                return fn(*a, **k)
            finally:
                _REPORT["forward_probe"] = R.forward_probe_report(probe, required)
                print("[v3-fp32all-forward] " + json.dumps({"batch": _REPORT["batch"], "probe": _REPORT["forward_probe"],
                                                            "precision": _REPORT["precision"]}), flush=True)
                _write_report()
                if not _REPORT["forward_probe"]["ok"]:
                    raise AssertionError(f"[v3-fp32all] forward probe failed: {_REPORT['forward_probe']}")
        return first_call

    for m in ("select_action", "predict_action_chunk"):
        if hasattr(policy, m):
            setattr(policy, m, wrap(getattr(policy, m)))
    return policy


E.make_policy = make_policy_all_fp32 if ALL_FP32 else make_policy_fp32
_CALLS = {"n": 0}


def _counted(fn):
    def f(*args, **kwargs):
        _CALLS["n"] += 1
        return fn(*args, **kwargs)
    return f


def _run_egl_pinned():
    """lerobot_eval via egl_pinned_eval.py, which re-executes the lerobot_eval module with runpy: install this
    wrapper's make_policy in every loaded LeRobot module that exports the original, so the fresh module's
    `from ... import make_policy` binds the wrapper; exit 4 if it was never called."""
    import runpy
    wrapped = _counted(E.make_policy)
    patched = []
    for name, mod in list(sys.modules.items()):
        if name.startswith("lerobot") and mod is not None and getattr(mod, "__dict__", {}).get("make_policy") is _orig:
            mod.make_policy = wrapped
            patched.append(name)
    E.make_policy = wrapped
    if not patched:
        raise RuntimeError("no LeRobot module exports make_policy; cannot install the fp32 wrapper")
    print(f"[v3-fp32-eval] make_policy wrapper installed in {patched}", flush=True)
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "egl_pinned_eval.py"), run_name="__main__")
    if _CALLS["n"] == 0:
        print("[v3-fp32-eval] ERROR: lerobot_eval never called the fp32 make_policy wrapper", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    if os.environ.get("V3_EGL_INDEX"):
        _run_egl_pinned()
    else:
        E.main()
