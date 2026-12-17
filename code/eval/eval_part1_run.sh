#!/usr/bin/env bash
# v3 · Part 1 evaluation of one training run's checkpoints on the workstation (local GPU policy).
# Protocol = sanity eval: LIBERO-Object, 256x256, n_action_steps=10, rename image->camera1/image2->camera2,
# seed 1000, fixed init states. Every checkpoint: 10 tasks x 10 init states (100 episodes, states 0-9).
# Final checkpoint: 10 tasks x 50 init states (500 episodes) = the paired final comparison.
# Usage: eval_part1_run.sh <run_name>   (checkpoints in ~/msd_v3/ckpts/<run_name>/<step>/pretrained_model)
# V3_LOCK: lock file serialising GPU jobs (default ~/msd_v3/ws_job.lock; the 5080 uses one lock per slot).
# Since 2026-11-27 all Part 1 evals run on the 5080 GPU 1 (part1_5080.sh); the workstation runs only the arms.
# Suite switch (2026-12-01, LIBERO-Spatial final comparison; default OFF): V3_SUITE unset/object = LIBERO-Object into
# results/part1/<run> exactly as before. V3_SUITE=spatial = --env.task=libero_spatial into results/part1_spatial/<run>,
# only for run names starting with sp_ (and an sp_ name needs V3_SUITE=spatial), and only with mujoco < 3.4.0
# (>= 3.4.0 breaks LIBERO-Spatial task 5: lerobot#4390).
set -euo pipefail
RUN=${1:?run}; PY=~/miniconda3/envs/msd_v3/bin/python
SUITE=${V3_SUITE:-object}
case "$SUITE:$RUN" in
  object:sp_*) echo "run $RUN is named sp_* (LIBERO-Spatial) but V3_SUITE is not spatial; refusing"; exit 1;;
  object:*) TASK=libero_object; OUT=~/msd_v3/results/part1/$RUN;;
  spatial:sp_*) TASK=libero_spatial; OUT=~/msd_v3/results/part1_spatial/$RUN
    $PY -I -c "import sys, mujoco; v = tuple(int(x) for x in mujoco.__version__.split('.')[:2]); sys.exit(0 if v < (3, 4) else 1)" \
      || { echo "mujoco >= 3.4.0 (or not importable) in $PY: refusing LIBERO-Spatial evals"; exit 1; };;
  spatial:*) echo "V3_SUITE=spatial needs a run name starting with sp_ (got $RUN); refusing"; exit 1;;
  *) echo "V3_SUITE must be object or spatial (got $SUITE)"; exit 1;;
esac
SRC=~/msd_v3/ckpts/$RUN; mkdir -p "$OUT"
export MUJOCO_GL=egl
COMMON=(--policy.device=cuda --policy.n_action_steps=10 --env.type=libero --env.task=$TASK
        --env.observation_height=256 --env.observation_width=256
        --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
        --seed=1000)
# V3_EGL_INDEX set (the 5080, since 2026-11-28 06:45): run through egl_pinned_eval.py so the simulator's EGL
# rendering sits on the same physical GPU as CUDA (before, it rendered on the 5080's display GPU 0; pixels are
# bit-identical on both GPUs, tested). Unset: plain lerobot_eval as before.
if [ -n "${V3_EGL_INDEX:-}" ]; then EVAL=(~/msd_v3/code/eval/egl_pinned_eval.py); else EVAL=(-m lerobot.scripts.lerobot_eval); fi
STEPS=$(ls "$SRC" | sort -n)
LAST=${FINAL_STEP:-020000}   # the 500-episode final runs only on the last training step
for S in $STEPS; do
  for N in 10 $( [ "$S" = "$LAST" ] && echo 50 ); do
    D="$OUT/step${S}_n${N}"; [ -f "$D/eval_info.json" ] && continue
    t0=$(date +%s)
    flock "${V3_LOCK:-$HOME/msd_v3/ws_job.lock}" $PY "${EVAL[@]}" --policy.path="$SRC/$S/pretrained_model" "${COMMON[@]}" \
      --eval.n_episodes=$N --eval.batch_size=10 --eval.use_async_envs=false --output_dir="$D" > "$D.log" 2>&1 || echo "FAILED $S n=$N"
    echo "$(date -Is) $RUN step $S n=$N $(grep -o "Success rate [0-9.]*% ([0-9]*/[0-9]*" "$D.log" | tail -1) wall=$(( $(date +%s) - t0 ))s"
  done
done
