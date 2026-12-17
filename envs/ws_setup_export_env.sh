#!/usr/bin/env bash
# v3 · Workstation export env "msd_export": Python 3.12 + torch 2.11 (matches the Jetson cp310 torch 2.11
# wheel used for the NX PyTorch baseline, so torch.export programs are version-compatible) +
# LeRobot e5be0c1 [smolvla] (same source tree as the eval env) + onnx / onnxruntime / onnxscript.
set -euo pipefail
ROOT=~/msd_v3
CONDA=~/miniconda3/bin/conda
echo "== $(date -Is) start"
if ! "$CONDA" env list | grep -q "^msd_export "; then
  "$CONDA" create -y -n msd_export python=3.12
fi
PY=~/miniconda3/envs/msd_export/bin/python
"$PY" -m pip install --upgrade pip wheel setuptools
"$PY" -m pip install "torch==2.11.*" "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -e "$ROOT/src/lerobot[smolvla,dataset]"
"$PY" -m pip install onnx onnxruntime onnxscript
"$PY" -m pip freeze > "$ROOT/logs/msd_export_pip_freeze.txt"
"$PY" - <<'EOF'
import torch, lerobot, onnx, onnxruntime, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
print("lerobot", lerobot.__version__, "transformers", transformers.__version__, "onnx", onnx.__version__, "ort", onnxruntime.__version__)
EOF
echo "== $(date -Is) done"
