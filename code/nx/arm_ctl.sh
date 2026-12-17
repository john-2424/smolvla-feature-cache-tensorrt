#!/usr/bin/env bash
# v3 · Start/stop one closed-loop arm on the NX: power logger + policy server, PIDs in files (no pkill -f).
# Usage: arm_ctl.sh start <arm> <suite> | arm_ctl.sh stop
set -uo pipefail
R=~/msd_v3; RUN=$R/run; mkdir -p "$RUN" $R/logs/arms
source $R/env.sh
# Exact interpreter + script path, anchored at ^, so it can never match an ssh/bash command line that merely mentions it.
PAT='^(python3|'"${MSD_V3_ROOT:-$HOME/msd_v3}"'/venv/bin/python) '"${MSD_V3_ROOT:-$HOME/msd_v3}"'/code/nx/(policy_server|power_logger)\.py'
port_busy() { ss -Hltn '( sport = :5555 )' | grep -q .; }
case "${1:?start|stop}" in
  start)
    ARM=${2:?arm}; SUITE=${3:?suite}; TAG=${ARM}_${SUITE}
    # Refuse to start next to anything left over (a stale server would answer under the wrong label).
    if pgrep -f "$PAT" > /dev/null || port_busy; then
      echo "REFUSING start $TAG: leftover processes or port 5555 busy:"; pgrep -af "$PAT"; exit 1
    fi
    case $ARM in
      torch_fp32) ARGS="--backend torch --programs $R/engines/smolvla_libero_fp32/torch_programs_cuda" ;;
      trt_fp16)   ARGS="--backend trt --engines $R/engines/smolvla_libero_fp16/fp16st" ;;
      trt_fp32)   ARGS="--backend trt --engines $R/engines/smolvla_libero_fp32/fp32" ;;
      torch_bf16) ARGS="--backend torch --programs $R/engines/smolvla_libero_native/torch_programs_cuda" ;;
      *) echo "unknown arm $ARM"; exit 1 ;;
    esac
    nohup python3 $R/code/nx/power_logger.py --out $R/logs/arms/power_$TAG.csv > /dev/null 2>&1 < /dev/null &
    echo $! > $RUN/power.pid
    nohup $R/venv/bin/python $R/code/nx/policy_server.py $ARGS --arm $ARM --port 5555 --log $R/logs/arms/requests_$TAG.jsonl \
      > $R/logs/arms/server_$TAG.log 2>&1 < /dev/null &
    echo $! > $RUN/server.pid
    for i in $(seq 1 120); do grep -q "ready" $R/logs/arms/server_$TAG.log && break; sleep 2; done
    grep -q "ready" $R/logs/arms/server_$TAG.log && echo "started $TAG" || { echo "server failed $TAG"; tail -5 $R/logs/arms/server_$TAG.log; exit 1; }
    ;;
  stop)
    for p in server power; do
      [ -f $RUN/$p.pid ] && { kill "$(cat $RUN/$p.pid)" 2>/dev/null; rm -f $RUN/$p.pid; }
    done
    sleep 3
    # Anything the PID files missed (e.g. a PID file overwritten by a failed start) is stopped too.
    LEFT=$(pgrep -f "$PAT"); [ -n "$LEFT" ] && { echo "stopping leftovers: $LEFT"; kill $LEFT; sleep 3; }
    for i in $(seq 1 10); do port_busy || break; sleep 1; done
    if pgrep -f "$PAT" > /dev/null || port_busy; then echo "STOP INCOMPLETE"; pgrep -af "$PAT"; exit 1; fi
    echo stopped ;;
esac
