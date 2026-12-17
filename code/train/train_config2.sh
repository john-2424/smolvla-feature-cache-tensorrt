#!/usr/bin/env bash
# v3 · Part 1 config 2 = config 1's recipe + the training-time vision cache, built INSIDE the job on
# the training GPU (its build time counts toward this run's GPU-hours).
# Usage: train_config2.sh <run_name> <steps> <save_freq> <num_workers> [seed]
# Suite switch (2026-12-01; default OFF): V3_SUITE unset/object = lerobot/libero_object_image exactly as before;
# V3_SUITE=spatial = lerobot/libero_spatial_image @ d86c0b9, only for run names starting with sp_ (and vice versa).
set -euo pipefail
RUN=${1:?run name}; STEPS=${2:?steps}; SAVE=${3:?save_freq}; NW=${4:?num_workers}; SEED=${5:-1000}
SUITE=${V3_SUITE:-object}
case "$SUITE:$RUN" in
  object:sp_*) echo "run $RUN is named sp_* (LIBERO-Spatial) but V3_SUITE is not spatial; refusing"; exit 1;;
  object:*) DREPO=lerobot/libero_object_image; DREV=e1e080d7df1d0a359dff5c86c222e047549f447f;;
  spatial:sp_*) DREPO=lerobot/libero_spatial_image; DREV=d86c0b94922572b3b657e1d1a3d01f0952ddeb46;;
  spatial:*) echo "V3_SUITE=spatial needs a run name starting with sp_ (got $RUN); refusing"; exit 1;;
  *) echo "V3_SUITE must be object or spatial (got $SUITE)"; exit 1;;
esac
PY=~/miniconda3/envs/msd_smolvla/bin/python
OUT=~/msd_v3/runs/$RUN; LOG=~/msd_v3/logs/$RUN
mkdir -p "$LOG" ~/msd_v3/runs ~/msd_v3/cache
[ -e "$OUT" ] && { echo "output dir exists: $OUT"; exit 1; }
BASE=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_base', revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'))")
export V3_DATA_REPO=$DREPO V3_DATA_REV=$DREV
export V3_DATA_ROOT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('$V3_DATA_REPO', repo_type='dataset', revision='$V3_DATA_REV', local_files_only=True))")
if [ "$SUITE" = spatial ] && [ ! -d "$V3_DATA_ROOT/data" ]; then
  echo "$DREPO@$DREV is not fully downloaded ($V3_DATA_ROOT has no data/); run setup/download_pinned.sh first"; exit 1; fi
export V3_RENAME='{"observation.images.image": "observation.images.camera1", "observation.images.wrist_image": "observation.images.camera2"}'
export V3_CACHE_DIR=~/msd_v3/cache/$RUN
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
{ echo "run=$RUN steps=$STEPS save=$SAVE workers=$NW seed=$SEED cache=$V3_CACHE_DIR start=$(date -Is)"; uptime; nvidia-smi -i 1 --query-gpu=name,driver_version,memory.used --format=csv,noheader;
  git -C ~/msd_smolvla_check/lerobot log -1 --format='lerobot %H'; $PY -c "import torch,lerobot;print('torch',torch.__version__,'lerobot',lerobot.__version__)"; } > "$LOG/meta.txt"
if [ "$SUITE" = spatial ]; then echo "suite=spatial data=$DREPO@$DREV" >> "$LOG/meta.txt"; fi
nvidia-smi -i 1 --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 100 > "$LOG/power.csv" &
PW=$!; trap 'kill $PW 2>/dev/null || true' EXIT
$PY ~/msd_v3/code/train/train_lerobot_cached.py \
  --policy.path="$BASE" --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=$V3_DATA_REPO --dataset.root="$V3_DATA_ROOT" --dataset.revision=$V3_DATA_REV \
  --rename_map="$V3_RENAME" \
  --batch_size=48 --steps="$STEPS" --save_freq="$SAVE" --log_freq=50 --seed="$SEED" --num_workers="$NW" \
  --env_eval_freq=0 --output_dir="$OUT" --job_name="$RUN" 2>&1 | tee "$LOG/train.log"
echo "end=$(date -Is)" >> "$LOG/meta.txt"
