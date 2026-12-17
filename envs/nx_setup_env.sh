#!/usr/bin/env bash
# v3 · Orin NX user-level env (no sudo): virtualenv with --system-site-packages so the system
# TensorRT 10.3 Python bindings stay visible, plus torch 2.11 (Jetson cp310 wheel, CUDA 12.6) for the
# PyTorch baselines (route A) and as the CUDA buffer allocator for the TensorRT runtime.
set -euo pipefail
ROOT=~/msd_v3
IDX=https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/
mkdir -p "$ROOT/logs"
echo "== $(date -Is) start"
python3 -m pip install --user --upgrade "virtualenv<21"
python3 -m virtualenv --system-site-packages "$ROOT/venv"
PIP="$ROOT/venv/bin/pip"; PY="$ROOT/venv/bin/python"
"$PIP" install --upgrade pip
"$PIP" install "torch==2.11.0" --index-url "$IDX" --extra-index-url https://pypi.org/simple
"$PIP" install onnx pyzmq
"$PIP" freeze > "$ROOT/logs/nx_venv_freeze.txt"
"$PY" - <<'EOF'
import torch, tensorrt as trt, numpy as np
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("tensorrt", trt.__version__, "numpy", np.__version__)
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
EOF
echo "== $(date -Is) done"
