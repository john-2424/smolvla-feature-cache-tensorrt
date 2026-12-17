#!/usr/bin/env bash
# v3 · Part 1 config 3 = config 2's recipe (bf16 action expert trained alone, LeRobot defaults, batch 48, same data,
# seed and dataloader) with the FULL PER-LAYER cache (cache/layer_cache.py) instead of the vision cache: the post-RoPE
# K/V of the image + language tokens for all 16 VLM layers (2,887,680 B/frame = 13 language slots, ~193 GB; or 3.6 MB,
# ~241 GB with V3_LAYER_LANG_SLOTS=max_length), built INSIDE the job on the training GPU (counted in this run's wall
# time and energy) and read from the NVMe every step by the DataLoader workers (cold: each row is dropped from the
# page cache after it is read). Compare 2 vs 3 = cache level only (H2). Per-step timing in steps.jsonl (data_s split
# into send_s = host-to-device copy and wait_s = waiting for the workers), disk and memory every 5 s in disk_mem.txt.
# Usage: train_config3.sh <run_name> <steps> <save_freq> <num_workers> [seed]
# Env, allowed in any run:
#   V3_LAYER_LANG_SLOTS=valid|max_length   stored language slots (default valid = 13; max_length = all 48)
#   V3_LAYER_CACHE_CLEANUP=1   delete the cache this run built when the script exits, whatever the exit status
# Env, TIMING runs only (steps <= 1000; refused for longer runs so a leaked export cannot confound a full run):
#   V3_CACHE_REUSE=<dir>  reuse a finished cache (the build is then NOT paid by this run; meta.txt says build_paid=no)
#   V3_LAYER_READ=main    synchronous reads in the training process (default worker)
#   V3_LAYER_COLD=0       keep the natural page cache (default 1 = every row read from the NVMe)
#   V3_BATCH=<n>          batch size (default 48)
#   V3_ARM=vision         the PAIRED CONFIG 2 timing arm: vision cache from V3_CACHE_REUSE (must hold emb.npy), same
#                         launcher, same steps.jsonl / disk_mem.txt instrumentation as the config 3 arm
# V3_EQUIV_TEST=1: equivalence smoke instead of training (steps argument must be 1): episodes 0-4, cache limited to
#   their rows, one batch of 48, loss + every trainable gradient cached vs uncached vs the noise floor, cached K/V vs
#   the uncached forward's own. Every path it writes or deletes carries the prefix equiv_c3_ (runs/, logs/, cache/),
#   so it can never touch a real run (review fix-config3, 2026-11-30). JSON: results/equivalence_c3_<run>.json.
set -euo pipefail
RUN=${1:?run name}; STEPS=${2:?steps}; SAVE=${3:?save_freq}; NW=${4:?num_workers}; SEED=${5:-1000}
# Suite switch (2026-12-01; default OFF): V3_SUITE unset/object = lerobot/libero_object_image exactly as before;
# V3_SUITE=spatial = lerobot/libero_spatial_image @ d86c0b9, only for run names starting with sp_ (and vice versa;
# in equivalence mode the check applies to the name given, e.g. sp_equiv -> paths equiv_c3_sp_equiv).
SUITE=${V3_SUITE:-object}
case "$SUITE:$RUN" in
  object:sp_*) echo "run $RUN is named sp_* (LIBERO-Spatial) but V3_SUITE is not spatial; refusing"; exit 1;;
  object:*) DREPO=lerobot/libero_object_image; DREV=e1e080d7df1d0a359dff5c86c222e047549f447f;;
  spatial:sp_*) DREPO=lerobot/libero_spatial_image; DREV=d86c0b94922572b3b657e1d1a3d01f0952ddeb46;;
  spatial:*) echo "V3_SUITE=spatial needs a run name starting with sp_ (got $RUN); refusing"; exit 1;;
  *) echo "V3_SUITE must be object or spatial (got $SUITE)"; exit 1;;
esac
EQUIV=${V3_EQUIV_TEST:-0}; ARM=${V3_ARM:-layer}; BS=${V3_BATCH:-48}; SLOTS=${V3_LAYER_LANG_SLOTS:-valid}
case "$SLOTS" in valid) NEED_GB=225;; max_length) NEED_GB=275;; *) echo "V3_LAYER_LANG_SLOTS must be valid or max_length"; exit 1;; esac
case "$ARM" in layer|vision) ;; *) echo "V3_ARM must be layer or vision"; exit 1;; esac
if [ "$EQUIV" = 1 ] && [ "$STEPS" != 1 ]; then
  echo "V3_EQUIV_TEST=1 is set but steps=$STEPS: refusing (a leaked export would turn a training line into a test)"; exit 1; fi
if [ "$STEPS" -gt 1000 ] && { [ -n "${V3_CACHE_REUSE:-}" ] || [ "${V3_LAYER_READ:-worker}" != worker ] || [ "${V3_LAYER_COLD:-1}" != 1 ] \
     || [ "$BS" != 48 ] || [ "$ARM" != layer ]; }; then
  echo "V3_CACHE_REUSE / V3_LAYER_READ / V3_LAYER_COLD / V3_BATCH / V3_ARM are for timing runs (<= 1000 steps) only; unset them for $RUN"; exit 1; fi
if [ "$ARM" = vision ] && { [ -z "${V3_CACHE_REUSE:-}" ] || [ ! -e "$V3_CACHE_REUSE/emb.npy" ] || [ "$EQUIV" = 1 ]; }; then
  echo "V3_ARM=vision needs V3_CACHE_REUSE=<a finished config 2 vision cache with emb.npy> and no V3_EQUIV_TEST"; exit 1; fi
PY=~/miniconda3/envs/msd_smolvla/bin/python
EXTRA=()
if [ "$EQUIV" = 1 ]; then
  OUT=~/msd_v3/runs/equiv_c3_$RUN; LOG=~/msd_v3/logs/equiv_c3_$RUN
  export V3_CACHE_DIR=~/msd_v3/cache/equiv_c3_$RUN V3_EQUIV_OUT=~/msd_v3/results/equivalence_c3_$RUN.json
  rm -rf "$V3_CACHE_DIR" "$OUT" "$LOG"   # equiv_c3_ paths only
  EXTRA=(--dataset.episodes='[0,1,2,3,4]' --save_checkpoint=false)
  BUILD=1
else
  OUT=~/msd_v3/runs/$RUN; LOG=~/msd_v3/logs/$RUN
  [ -e "$OUT" ] && { echo "output dir exists: $OUT"; exit 1; }
  export V3_STEP_OUT=$LOG/steps.jsonl
  if [ -n "${V3_CACHE_REUSE:-}" ]; then  # timing run (<= 1000 steps): no checkpoint (saves ~1 GB and its write time)
    export V3_CACHE_DIR=$V3_CACHE_REUSE; BUILD=0; EXTRA=(--save_checkpoint=false)
  else
    export V3_CACHE_DIR=~/msd_v3/cache/$RUN; BUILD=1
  fi
fi
# LeRobot creates $OUT only at the first checkpoint: after a crash before it, keep the dead attempt's logs apart
# (steps.jsonl is appended to) and rebuild its cache, so the rerun pays the build like every other run
PREV=""
if [ -d "$LOG" ] && [ -n "$(ls -A "$LOG")" ]; then PREV="$LOG.aborted_$(date +%Y%m%dT%H%M%S)"; mv "$LOG" "$PREV"; echo "previous attempt's logs moved to $PREV"; fi
mkdir -p "$LOG" ~/msd_v3/runs ~/msd_v3/cache ~/msd_v3/results
if [ "$BUILD" = 1 ] && [ -e "$V3_CACHE_DIR" ]; then
  [ -e "$V3_CACHE_DIR/emb.npy" ] && { echo "$V3_CACHE_DIR holds a vision cache, not this run's layer cache: refusing to delete it"; exit 1; }
  echo "removing this run's leftover layer cache $V3_CACHE_DIR ($(du -sh "$V3_CACHE_DIR" | cut -f1)); it is rebuilt in-job" | tee -a "$LOG/meta.txt"
  rm -rf "$V3_CACHE_DIR"
fi
if [ "$BUILD" = 1 ] && [ "$EQUIV" != 1 ]; then  # also checked in layer_cache.py (need + 30 GB)
  FREE=$(df --output=avail -B1G ~/msd_v3/cache | tail -1 | tr -d ' ')
  [ "$FREE" -lt "$NEED_GB" ] && { echo "only ${FREE} GB free under ~/msd_v3/cache; the layer cache ($SLOTS) needs ${NEED_GB} GB incl. margin"; exit 1; }
fi
BASE=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_base', revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'))")
export V3_DATA_REPO=$DREPO V3_DATA_REV=$DREV
export V3_DATA_ROOT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('$V3_DATA_REPO', repo_type='dataset', revision='$V3_DATA_REV', local_files_only=True))")
if [ "$SUITE" = spatial ] && [ ! -d "$V3_DATA_ROOT/data" ]; then
  echo "$DREPO@$DREV is not fully downloaded ($V3_DATA_ROOT has no data/); run setup/download_pinned.sh first"; exit 1; fi
export V3_RENAME='{"observation.images.image": "observation.images.camera1", "observation.images.wrist_image": "observation.images.camera2"}'
if [ "$ARM" = layer ]; then
  export V3_LAYER_CACHE=1 V3_LAYER_READ=${V3_LAYER_READ:-worker} V3_LAYER_COLD=${V3_LAYER_COLD:-1} V3_LAYER_LANG_SLOTS=$SLOTS
  CFG=3
else
  unset V3_LAYER_CACHE; CFG="2(timing arm)"
fi
if [ "$EQUIV" = 1 ]; then
  # rows of episodes 0-4 (the cache is keyed by the global 'index'; a smaller limit would crash, log 2026-11-29)
  export V3_CACHE_LIMIT=$($PY -I -c "from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata as M; m=M('$V3_DATA_REPO', root='$V3_DATA_ROOT', revision='$V3_DATA_REV'); print(int(m.episodes['dataset_to_index'][4]))")
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
{ echo "run=$RUN config=$CFG arm=$ARM read=${V3_LAYER_READ:-} cold=${V3_LAYER_COLD:-} lang_slots=$SLOTS steps=$STEPS save=$SAVE workers=$NW batch=$BS seed=$SEED cache=$V3_CACHE_DIR build_paid=$([ "$BUILD" = 1 ] && echo yes || echo no) equiv=$EQUIV previous_attempt=${PREV:-none} start=$(date -Is)"; uptime; nvidia-smi -i 1 --query-gpu=name,driver_version,memory.used --format=csv,noheader;
  df -h ~/msd_v3/cache | tail -1; free -g | sed -n 2p; lsblk -d -o NAME,MODEL,SIZE | grep -i nvme || true
  git -C ~/msd_smolvla_check/lerobot log -1 --format='lerobot %H'; $PY -c "import torch,lerobot;print('torch',torch.__version__,'lerobot',lerobot.__version__)";
  md5sum ~/msd_v3/code/train/train_lerobot_cached.py ~/msd_v3/code/cache/layer_cache.py ~/msd_v3/code/cache/vision_cache.py || true; } >> "$LOG/meta.txt"
if [ "$SUITE" = spatial ]; then echo "suite=spatial data=$DREPO@$DREV" >> "$LOG/meta.txt"; fi
nvidia-smi -i 1 --query-gpu=timestamp,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 100 > "$LOG/power.csv" &
PW=$!
# system-wide disk and memory every 5 s (H2: NVMe read rate, page cache and available RAM during the run)
( while true; do echo "$(date +%s) $(awk '$3 ~ /^nvme[0-9]+n[0-9]+$/ {r+=$6; w+=$10} END {print r*512, w*512}' /proc/diskstats) $(awk '/MemAvailable|^Cached/ {printf "%s ", $2}' /proc/meminfo)"; sleep 5; done ) > "$LOG/disk_mem.txt" &
DM=$!
finish() {  # runs on EVERY exit (success, crash, assert, oomd kill of the python child): no 193 GB leftovers
  rc=$?; set +e
  kill $PW $DM 2>/dev/null
  echo "end=$(date -Is) rc=$rc" >> "$LOG/meta.txt"
  if [ "$ARM" = layer ] && [ -e "$V3_CACHE_DIR/meta.json" ]; then
    $PY -I -c "import json,sys; m=json.load(open(sys.argv[1])); print('layer_cache', json.dumps({k: m.get(k) for k in ('n_frames','lang_slots','lang_slots_mode','bytes_per_frame','total_bytes','build_wall_s','build_gpu_s','build_write_s','built')}))" "$V3_CACHE_DIR/meta.json" >> "$LOG/meta.txt"
  fi
  if [ "$BUILD" = 1 ] && [ "$ARM" = layer ]; then
    rm -f "$V3_CACHE_DIR/kv.npy.partial"
    if [ "${V3_LAYER_CACHE_CLEANUP:-0}" = 1 ] && [ -d "$V3_CACHE_DIR" ]; then
      du -sh "$V3_CACHE_DIR" >> "$LOG/meta.txt"; rm -rf "$V3_CACHE_DIR"; echo "cache removed $(date -Is)" >> "$LOG/meta.txt"
    fi
  fi
}
trap finish EXIT
$PY ~/msd_v3/code/train/train_lerobot_cached.py \
  --policy.path="$BASE" --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=$V3_DATA_REPO --dataset.root="$V3_DATA_ROOT" --dataset.revision=$V3_DATA_REV \
  --rename_map="$V3_RENAME" \
  --batch_size="$BS" --steps="$STEPS" --save_freq="$SAVE" --log_freq=50 --seed="$SEED" --num_workers="$NW" \
  --env_eval_freq=0 --output_dir="$OUT" --job_name="$RUN" "${EXTRA[@]}" 2>&1 | tee "$LOG/train.log"
