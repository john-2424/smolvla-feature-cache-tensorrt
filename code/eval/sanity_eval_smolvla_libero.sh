#!/usr/bin/env bash
# v3 · Sanity eval of the published checkpoint lerobot/smolvla_libero on LIBERO-Object.
# Reference: lerobot#4614 reports ~90% (720/800 at 360 px; 364/400 at 256 px) with n_action_steps=10.
# Protocol: LeRobot 0.7.1 @ e5be0c1, MuJoCo 3.3.7, 256x256 observations (the checkpoint's training size),
# n_action_steps=10, camera rename image->camera1, image2->camera2, env fps 20 (default), seed 1000.
# Stage 1: smoke test, task 0, 5 episodes, batch 1 (measures seconds per episode).
# Stage 2: full suite, 10 tasks x 50 episodes, batch 10 (stride 10 covers fixed init states 0..49).
set -euo pipefail
PY=~/miniconda3/envs/msd_v3/bin/python
CKPT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_libero', revision='a24f1f380461b665158d52acd140152c79e8b36d', local_files_only=True))")
OUT=~/msd_v3/results/sanity_smolvla_libero
mkdir -p "$OUT"
export MUJOCO_GL=egl
COMMON=(--policy.path="$CKPT" --policy.device=cuda --policy.n_action_steps=10
        --env.type=libero --env.task=libero_object --env.observation_height=256 --env.observation_width=256
        --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'
        --seed=1000)
echo "== $(date -Is) smoke: task 0, 5 episodes"
t0=$(date +%s)
$PY -m lerobot.scripts.lerobot_eval "${COMMON[@]}" --env.task_ids='[0]' --eval.n_episodes=5 --eval.batch_size=1 \
    --output_dir="$OUT/smoke" 2>&1 | tail -n 25
echo "== smoke wall time $(( $(date +%s) - t0 )) s"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "== $(date -Is) full: 10 tasks x 50 episodes, batch 10"
t0=$(date +%s)
$PY -m lerobot.scripts.lerobot_eval "${COMMON[@]}" --eval.n_episodes=50 --eval.batch_size=10 \
    --output_dir="$OUT/full_500" 2>&1 | tail -n 40
echo "== full wall time $(( $(date +%s) - t0 )) s"
echo "== $(date -Is) done"
