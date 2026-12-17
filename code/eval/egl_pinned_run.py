"""v3 · Run any Python SCRIPT with the simulator's EGL rendering pinned to the same physical GPU as CUDA (GPU 1 on the 5080).

Same pinning and the same verification as egl_pinned_eval.py (see its docstring: robosuite's import-time assert, EGL
index order differs from nvidia-smi order, EGL index 0 = physical GPU 1 on the 5080), but it then runs the given
script instead of lerobot_eval. Added 2026-12-01 for the LIBERO-Spatial stage-0 convention check
(checks/dataset_env_convention.py), which builds LiberoEnv and so would otherwise render on the display GPU 0.
egl_pinned_eval.py itself is unchanged (running chains use it).
Usage: V3_EGL_INDEX=0 V3_RENDER_GPU=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python egl_pinned_run.py <script.py> [args...]
Exit 3 if the probe context does not sit on V3_RENDER_GPU; otherwise the script's own exit status.
"""
import os, re, runpy, subprocess, sys

assert len(sys.argv) >= 2 and sys.argv[1].endswith(".py"), "usage: egl_pinned_run.py <script.py> [args...]"
idx = os.environ.get("V3_EGL_INDEX", "")
want_gpu = os.environ.get("V3_RENDER_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
assert idx.isdigit() and want_gpu.isdigit(), "set V3_EGL_INDEX and a single-digit CUDA_VISIBLE_DEVICES/V3_RENDER_GPU"
os.environ["MUJOCO_GL"] = "egl"
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
import robosuite.utils.binding_utils  # noqa: E402,F401  (import-time assert runs with the variable unset)
os.environ["MUJOCO_EGL_DEVICE_ID"] = idx

import mujoco  # noqa: E402
from robosuite.renderers.context.egl_context import EGLGLContext  # noqa: E402

ctx = EGLGLContext(max_width=64, max_height=64, device_id=-1); ctx.make_current()
_m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")
_r = mujoco.MjrContext(_m, mujoco.mjtFontScale.mjFONTSCALE_100)
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
gpus = {m.group(1) for m in re.finditer(r"^\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(C|G|C\+G)\s", smi, re.M)
        if int(m.group(2)) == os.getpid() and "G" in m.group(3)}
del _r; ctx.free()
if gpus != {want_gpu}:
    print(f"[egl_pinned_run] EGL index {idx} renders on GPU(s) {sorted(gpus)}, expected {want_gpu}; refusing to run",
          flush=True)
    sys.exit(3)
print(f"[egl_pinned_run] EGL index {idx} -> GPU {want_gpu} verified; running {sys.argv[1]}", flush=True)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
