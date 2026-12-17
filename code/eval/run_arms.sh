#!/usr/bin/env bash
# v3 · Laptop-side runner for the pre-registered Part 2 arms (frozen 2026-11-26 19:15):
# suite by suite, arms alternating; for each (suite, arm): start the NX power logger + server, run all
# 10 tasks x 50 fixed init states on the workstation (under the workstation job lock), stop the NX side.
# Usage: run_arms.sh <nx user@host> <ws user@host> "<suites>" "<arms>" [episodes_per_task] [task_ids_json]
set -uo pipefail
# Single instance: a second runner (e.g. a forgotten one) must never run beside this one.
exec 9> ~/msd_v3/arms_runner.lock; flock -n 9 || { echo "$(date -Is) another arms runner holds ~/msd_v3/arms_runner.lock; exiting"; exit 1; }
NX=${1:?}; WS=${2:?}; SUITES=${3:?}; ARMS=${4:?}; NEP=${5:-50}; TIDS=${6:-}
NXIP=${NX#*@}
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=30"
for S in $SUITES; do
  for A in $ARMS; do
    if $SSH "$WS" "ls ~/msd_v3/results/closed_loop/$A/$S/run_*/eval_info.json >/dev/null 2>&1" && [ -z "$TIDS" ]; then
      echo "$(date -Is) skip $A $S (done)"; continue
    fi
    echo "$(date -Is) start $A $S"
    $SSH "$NX" "bash ~/msd_v3/code/nx/arm_ctl.sh stop" || { echo "$(date -Is) NX stop incomplete before $A $S; halting runner"; exit 1; }
    $SSH "$NX" "bash ~/msd_v3/code/nx/arm_ctl.sh start $A $S" || { echo "$(date -Is) NX start failed for $A $S; halting runner"; exit 1; }
    $SSH "$WS" "flock ~/msd_v3/ws_job.lock env V3_SERVER=tcp://$NXIP:5555 bash ~/msd_v3/code/eval/run_remote_eval.sh $A $S $NEP 10 '$TIDS'" 2>&1 | grep -E "Success rate|wall_s|Error|Traceback" | cut -c1-220
    $SSH "$NX" "bash ~/msd_v3/code/nx/arm_ctl.sh stop" > /dev/null
    if $SSH "$WS" "ls ~/msd_v3/results/closed_loop/$A/$S/run_*/eval_info.json >/dev/null 2>&1"; then echo "$(date -Is) end $A $S OK"; else echo "$(date -Is) end $A $S FAILED (no eval_info.json; rerun the runner to retry)"; fi
  done
done
echo "$(date -Is) all done"
