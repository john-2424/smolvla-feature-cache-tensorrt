#!/usr/bin/env bash
# v3 · Part 1 config 1 = LeRobot's unchanged SmolVLA recipe (expert-only, frozen vision + language,
# default 16-bit storage, no cache), fine-tuned from lerobot/smolvla_base on lerobot/libero_object_image.
# Usage: train_config1.sh <run_name> <steps> <save_freq> <num_workers> [seed]
# Runs on the 5080 desktop, GPU 1 only (PCI order), with a 10 Hz power log on that GPU.
# Suite switch (2026-12-01, LIBERO-Spatial final comparison; default OFF): V3_SUITE unset or "object" trains on
# lerobot/libero_object_image exactly as before. V3_SUITE=spatial trains on lerobot/libero_spatial_image @ d86c0b9 and
# needs a run name starting with sp_; an sp_ run name needs V3_SUITE=spatial (a leaked export cannot retarget a run).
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
OUT=~/msd_v3/runs/$RUN
LOG=~/msd_v3/logs/$RUN
mkdir -p "$LOG" ~/msd_v3/runs
[ -e "$OUT" ] && { echo "output dir exists: $OUT"; exit 1; }
BASE=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_base', revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'))")
DATA=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('$DREPO', repo_type='dataset', revision='$DREV', local_files_only=True))")
if [ "$SUITE" = spatial ] && [ ! -d "$DATA/data" ]; then
  echo "$DREPO@$DREV is not fully downloaded ($DATA has no data/); run setup/download_pinned.sh first"; exit 1; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
{ echo "run=$RUN steps=$STEPS save=$SAVE workers=$NW seed=$SEED start=$(date -Is)"; uptime; nvidia-smi -i 1 --query-gpu=name,driver_version,memory.used --format=csv,noheader;
  git -C ~/msd_smolvla_check/lerobot log -1 --format='lerobot %H'; $PY -c "import torch,lerobot;print('torch',torch.__version__,'lerobot',lerobot.__version__)"; } > "$LOG/meta.txt"
if [ "$SUITE" = spatial ]; then echo "suite=spatial data=$DREPO@$DREV" >> "$LOG/meta.txt"; fi
nvidia-smi -i 1 --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 100 > "$LOG/power.csv" &
PW=$!
trap 'kill $PW 2>/dev/null || true' EXIT
$PY -m lerobot.scripts.lerobot_train \
  --policy.path="$BASE" --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=$DREPO --dataset.root="$DATA" --dataset.revision=$DREV \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.wrist_image": "observation.images.camera2"}' \
  --batch_size=48 --steps="$STEPS" --save_freq="$SAVE" --log_freq=50 --seed="$SEED" --num_workers="$NW" \
  --env_eval_freq=0 --output_dir="$OUT" --job_name="$RUN" 2>&1 | tee "$LOG/train.log"
echo "end=$(date -Is)" >> "$LOG/meta.txt"
