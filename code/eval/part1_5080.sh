#!/usr/bin/env bash
# v3 · Part 1 checkpoint evaluations on the 5080, GPU 1 only (moved off the workstation 2026-11-27).
# One "slot" = one process chain; several slots can share GPU 1 (each eval ~3 GB GPU, ~10 GB RAM).
# For each run: prepare every checkpoint for evaluation WITHOUT touching the training output
# (weights symlinked, configs copied, then fix_ckpt_features.py on the copy), then eval_part1_run.sh.
# Usage (inside a systemd user scope, after gpu_preflight.sh said OK): part1_5080.sh <slot> <run> [<run> ...]
set -uo pipefail
SLOT=${1:?slot}; shift
exec 9> ~/msd_v3/part1_slot$SLOT.runner.lock; flock -n 9 || { echo "$(date -Is) slot $SLOT already running"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 V3_LOCK=$HOME/msd_v3/part1_slot$SLOT.job.lock
# EGL index 0 = physical GPU 1 on this machine (measured 2026-11-28; EGL order differs from nvidia-smi order).
# egl_pinned_eval.py re-checks this with nvidia-smi before every eval and refuses to run on a mismatch.
export V3_EGL_INDEX=0 V3_RENDER_GPU=1
PY=~/miniconda3/envs/msd_v3/bin/python
# V3_SUITE=spatial (2026-12-01; default OFF): the features come from the Spatial training dataset (identical to Object's:
# image/wrist_image 256x256x3, state 8), and eval_part1_run.sh evaluates on LIBERO-Spatial into results/part1_spatial/.
case "${V3_SUITE:-object}" in
  spatial) DREPO=lerobot/libero_spatial_image; DREV=d86c0b94922572b3b657e1d1a3d01f0952ddeb46;;
  *) DREPO=lerobot/libero_object_image; DREV=e1e080d7df1d0a359dff5c86c222e047549f447f;;
esac
INFO="$($PY -c "from huggingface_hub import snapshot_download as s; print(s('$DREPO', repo_type='dataset', revision='$DREV', local_files_only=True))")/meta/info.json"
for R in "$@"; do
  echo "=== slot $SLOT $R $(date -Is)"
  for S in $(ls ~/msd_v3/runs/$R/checkpoints | grep -E '^[0-9]+$'); do
    SRC=~/msd_v3/runs/$R/checkpoints/$S/pretrained_model; D=~/msd_v3/ckpts/$R/$S/pretrained_model
    [ -f "$D/config.orig.json" ] && continue
    mkdir -p "$D"
    for f in "$SRC"/*; do
      case "$f" in *.safetensors) ln -sf "$f" "$D/";; *) cp -r "$f" "$D/";; esac
    done
    python3 -I ~/msd_v3/code/eval/fix_ckpt_features.py "$D" "$INFO" | tail -1
  done
  bash ~/msd_v3/code/eval/eval_part1_run.sh "$R"
done
echo "=== slot $SLOT done $(date -Is)"
