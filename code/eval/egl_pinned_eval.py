"""v3 · Run lerobot_eval with the simulator's EGL rendering on the SAME physical GPU as CUDA (GPU 1 on the 5080).

Why (found 2026-11-28 06:30): CUDA_VISIBLE_DEVICES=1 (with CUDA_DEVICE_ORDER=PCI_BUS_ID) puts the policy on GPU 1,
but robosuite's EGL context picks EGL device index int(CUDA_VISIBLE_DEVICES) = 1, and EGL enumerates the GPUs in a
different order: EGL index 1 = nvidia-smi GPU 0 (the display GPU), EGL index 0 = GPU 1 (measured with a MuJoCo
context per index + nvidia-smi). So every LIBERO eval rendered on the display GPU (~3.5-5 GB each); with 4 eval
slots GPU 0 filled up (14.8 / 16.3 GB) and evals hung or died while creating environments.
robosuite.utils.binding_utils asserts at IMPORT time that MUJOCO_EGL_DEVICE_ID is a substring of
CUDA_VISIBLE_DEVICES ("0" in "1" fails), while egl_context reads MUJOCO_EGL_DEVICE_ID at CONTEXT-CREATION time.
So this launcher imports binding_utils with the variable unset, then sets it, then runs lerobot_eval unchanged.
Before running, it creates one MuJoCo EGL context on that index and checks with nvidia-smi that the context sits
on the expected physical GPU (V3_RENDER_GPU, nvidia-smi index, default = CUDA_VISIBLE_DEVICES); else exit 3.
Usage: V3_EGL_INDEX=0 python egl_pinned_eval.py <lerobot_eval arguments>
"""
import os, re, runpy, subprocess, sys

idx = os.environ.get("V3_EGL_INDEX", "")
want_gpu = os.environ.get("V3_RENDER_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
assert idx.isdigit() and want_gpu.isdigit(), "set V3_EGL_INDEX and a single-digit CUDA_VISIBLE_DEVICES/V3_RENDER_GPU"
os.environ["MUJOCO_GL"] = "egl"
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
import robosuite.utils.binding_utils  # noqa: E402,F401  (import-time assert runs with the variable unset)
os.environ["MUJOCO_EGL_DEVICE_ID"] = idx

import mujoco  # noqa: E402
from robosuite.renderers.context.egl_context import EGLGLContext  # noqa: E402

# The probe must use robosuite's EGLGLContext (LIBERO's own render path, which reads MUJOCO_EGL_DEVICE_ID per
# context), NOT mujoco.GLContext: mujoco.egl picks its display once at import time, before the variable is set.
# Negative test: V3_EGL_INDEX=1 V3_RENDER_GPU=1 must exit 3 on the 5080.
ctx = EGLGLContext(max_width=64, max_height=64, device_id=-1); ctx.make_current()
_m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")
_r = mujoco.MjrContext(_m, mujoco.mjtFontScale.mjFONTSCALE_100)
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
gpus = {m.group(1) for m in re.finditer(r"^\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(C|G|C\+G)\s", smi, re.M)
        if int(m.group(2)) == os.getpid() and "G" in m.group(3)}
del _r; ctx.free()
if gpus != {want_gpu}:
    print(f"[egl_pinned_eval] EGL index {idx} renders on GPU(s) {sorted(gpus)}, expected {want_gpu}; refusing to run",
          flush=True)
    sys.exit(3)
print(f"[egl_pinned_eval] EGL index {idx} -> GPU {want_gpu} verified", flush=True)
sys.argv = ["lerobot_eval"] + sys.argv[1:]
runpy.run_module("lerobot.scripts.lerobot_eval", run_name="__main__", alter_sys=True)
