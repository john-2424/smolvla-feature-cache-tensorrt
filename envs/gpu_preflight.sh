#!/usr/bin/env bash
# GPU preflight for runs on a shared two-GPU desktop (added 2026-11-25).
# Rule: run this before ANY job longer than ~5 minutes. Do not launch on STOP.
# This project uses GPU 1 only (GPU 0 drives the display). Override: GPU=0 bash gpu_preflight.sh
# Usage: bash gpu_preflight.sh    (exit 0 = OK to launch, exit 1 = STOP)
set -u
GPU="${GPU:-1}"
MAX_USED_MIB="${MAX_USED_MIB:-1000}"   # more than this already in use on the GPU = someone else is on it

echo "== $(date '+%Y-%m-%d %H:%M:%S') on $(hostname) =="
echo "== Logged-in users (who) =="
who
echo
echo "== GPU ${GPU} =="
nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv || { echo "STOP: nvidia-smi failed"; exit 1; }
UUID="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
PROCS="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep "$UUID" || true)"
echo "== Compute processes on GPU ${GPU} =="
echo "${PROCS:-none}"
USED="$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
echo
echo "== CPU load (uptime) =="
uptime
echo
if [ -n "$PROCS" ] || [ "$USED" -gt "$MAX_USED_MIB" ]; then
  echo "STOP: GPU ${GPU} is in use (${USED} MiB used). Do not launch. Wait until it is free."
  exit 1
fi
echo "OK: GPU ${GPU} is free (${USED} MiB used). Launch inside tmux with: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU} <command>"
echo "Note: inside the job, PyTorch will call this GPU cuda:0 (it only sees the one GPU you exposed)."
