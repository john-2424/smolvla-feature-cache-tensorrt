#!/usr/bin/env bash
# v3 · Closed-loop LIBERO eval with the policy served from the NX (see remote_eval.py).
# Usage: run_remote_eval.sh <arm_label> <suite> <n_episodes_per_task> <batch> [task_ids_json] [ckpt_dir]
# Requires V3_SERVER (tcp://<nx>:5555). Same protocol as the sanity eval: 256x256, n_action_steps=10,
# rename image->camera1 / image2->camera2, seed 1000, MuJoCo 3.3.7.
set -euo pipefail
ARM=${1:?arm}; SUITE=${2:?suite}; NEP=${3:?episodes per task}; BS=${4:?batch}; TIDS=${5:-}; CKPT=${6:-}
PY=~/miniconda3/envs/msd_v3/bin/python
[ -z "$CKPT" ] && CKPT=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('lerobot/smolvla_libero', revision='a24f1f380461b665158d52acd140152c79e8b36d', local_files_only=True))")
OUT=~/msd_v3/results/closed_loop/$ARM/$SUITE; mkdir -p "$OUT" ~/msd_v3/logs
export MUJOCO_GL=egl V3_ARM=$ARM V3_SUITE=$SUITE V3_REQ_LOG=~/msd_v3/logs/remote_${ARM}_${SUITE}.jsonl
EXTRA=(); [ -n "$TIDS" ] && EXTRA+=(--env.task_ids="$TIDS")
t0=$(date +%s)
$PY ~/msd_v3/code/eval/remote_eval.py --policy.path="$CKPT" --policy.device=cpu --policy.n_action_steps=10 \
  --env.type=libero --env.task=$SUITE --env.observation_height=256 --env.observation_width=256 \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --seed=1000 --eval.n_episodes=$NEP --eval.batch_size=$BS --eval.use_async_envs=false --output_dir="$OUT/run_$(date +%Y%m%d_%H%M%S)" "${EXTRA[@]}" 2>&1 \
  | grep -E "Success rate|pc_success|Error|Traceback|eval_ep_s" | tail -n 8
echo "wall_s=$(( $(date +%s) - t0 ))"
