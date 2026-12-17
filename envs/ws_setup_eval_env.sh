#!/usr/bin/env bash
# v3 · Workstation evaluation env: Python 3.12 + LeRobot e5be0c1 [libero,smolvla] + MuJoCo 3.3.7 (EGL).
# Everything stays inside ~/msd_v3 and the conda env "msd_v3"; nothing system-wide, no sudo.
# Usage (in tmux):  bash ws_setup_eval_env.sh 2>&1 | tee ~/msd_v3/logs/ws_setup_eval_env.log
set -euo pipefail
LEROBOT_COMMIT=e5be0c1
ROOT=~/msd_v3
CONDA=~/miniconda3/bin/conda
mkdir -p "$ROOT/logs" "$ROOT/src"
echo "== $(date -Is) start on $(hostname -s)"

if [ ! -d "$ROOT/src/lerobot/.git" ]; then
  git clone https://github.com/huggingface/lerobot.git "$ROOT/src/lerobot"
fi
git -C "$ROOT/src/lerobot" fetch --quiet origin
git -C "$ROOT/src/lerobot" checkout --quiet "$LEROBOT_COMMIT"
echo "lerobot at $(git -C "$ROOT/src/lerobot" log -1 --format='%H %cd')"

if ! "$CONDA" env list | grep -q "^msd_v3 "; then
  "$CONDA" create -y -n msd_v3 python=3.12
fi
PY=~/miniconda3/envs/msd_v3/bin/python
"$PY" -m pip install --upgrade pip wheel setuptools
export CMAKE_POLICY_VERSION_MINIMUM=3.5   # egl-probe build fix, if needed
"$PY" -m pip install -e "$ROOT/src/lerobot[libero,smolvla]"
"$PY" -m pip install "mujoco==3.3.7"      # pin: >=3.4.0 breaks libero_spatial task 5 (lerobot#4390)
"$PY" -m pip freeze > "$ROOT/logs/msd_v3_pip_freeze.txt"
"$PY" - <<'EOF'
import torch, lerobot, mujoco, importlib
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available() and torch.cuda.get_device_name(0))
print("lerobot", lerobot.__version__, "mujoco", mujoco.__version__)
for m in ["libero", "robosuite", "transformers"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "IMPORT FAILED", e)
EOF
echo "== $(date -Is) done"
