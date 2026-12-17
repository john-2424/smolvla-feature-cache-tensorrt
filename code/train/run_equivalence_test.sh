#!/usr/bin/env bash
# v3 · Gradient-equality test for the vision cache, through LeRobot's real training path
# (dataset -> dataloader -> rename -> preprocessor -> policy.forward), on one batch.
# Usage: run_equivalence_test.sh <python> <batch_size> <tag> [extra lerobot-train args]
set -euo pipefail
PY=${1:?python}; BS=${2:?batch}; TAG=${3:?tag}; shift 3
CODE=~/msd_v3/code
BASE=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_base', revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'))")
# Dataset: LIBERO-Object (Part 1) by default; N6 (2026-11-29) overrides V3_DATA_REPO / V3_DATA_REV / V3_RENAME
# to run the same test on lerobot/libero (MP4 video), before its first training run.
export V3_DATA_REPO=${V3_DATA_REPO:-lerobot/libero_object_image} V3_DATA_REV=${V3_DATA_REV:-e1e080d7df1d0a359dff5c86c222e047549f447f}
export V3_DATA_ROOT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('$V3_DATA_REPO', repo_type='dataset', revision='$V3_DATA_REV', local_files_only=True))")
export V3_RENAME=${V3_RENAME:-'{"observation.images.image": "observation.images.camera1", "observation.images.wrist_image": "observation.images.camera2"}'}
export V3_CACHE_DIR=~/msd_v3/cache/equiv_$TAG V3_CACHE_LIMIT=${V3_CACHE_LIMIT:-1000}
export V3_EQUIV_TEST=1 V3_EQUIV_OUT=~/msd_v3/results/equivalence_$TAG.json
rm -rf "$V3_CACHE_DIR" ~/msd_v3/runs/equiv_$TAG; mkdir -p ~/msd_v3/results
$PY $CODE/train/train_lerobot_cached.py \
  --policy.path="$BASE" --policy.push_to_hub=false \
  --dataset.repo_id=$V3_DATA_REPO --dataset.root="$V3_DATA_ROOT" --dataset.revision=$V3_DATA_REV \
  --dataset.episodes='[0,1,2,3,4]' \
  --rename_map="$V3_RENAME" --batch_size=$BS --steps=1 --save_checkpoint=false --log_freq=1 --seed=1000 --num_workers=4 \
  --env_eval_freq=0 --output_dir=~/msd_v3/runs/equiv_$TAG --job_name=equiv_$TAG "$@"
