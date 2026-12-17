#!/usr/bin/env bash
# v3 · Build TensorRT engines on the Orin NX with trtexec (TensorRT 10.3, JetPack 6.2.x).
# Usage: build_engines.sh <tag> <precision> [stages...]
#   precision: fp32   -> --noTF32 (strict FP32; separates TRT bugs from precision effects)
#              fp16n  -> --fp16 (naive FP16: default flags, the expected-to-fail baseline)
#              fp16st -> --stronglyTyped (precision taken from the ONNX graph's own types)
#   INT8 (added 2026-11-30; the cases above are unchanged):
#              int8q    -> --stronglyTyped on the FP16 graph + transplanted Q/DQ (primary INT8)
#              int8q32  -> --stronglyTyped --noTF32 on the FP32 graph + Q/DQ (INT8 without FP16 elsewhere)
#              int8q32tf-> --stronglyTyped on the FP32 graph + Q/DQ (TF32 allowed; fallback if T5 rejects --noTF32)
#              int8best -> --best on the FP32 graph + Q/DQ (weak typing, the ModelOpt guide's deploy line; secondary)
#              int8wo   -> --stronglyTyped (T6 diagnostic: DQ-only INT8 weights)
#              int8n    -> --int8 --fp16 --calib=$CALIB_DIR/<stage>.cache on the FP32 graph (naive implicit INT8)
#              int8n32  -> --int8 --noTF32 --calib=... (implicit INT8 without FP16 freedom)
#              int8n0   -> --int8 --fp16, NO calibration cache (random ranges: LATENCY ONLY, never a parity verdict)
# Env overrides (all optional, unset = the old behaviour): ONNX_DIR (input graphs), OUT_DIR (output folder,
#   default <engines>/<tag>/<precision>), CALIB_DIR (default <engines>/<tag>/calib).
# Writes <engine>.plan, build log, layer info (JSON) for the engine audit, and the power mode used.
set -euo pipefail
TAG=${1:?tag}; PREC=${2:?precision}; shift 2
STAGES=${*:-"vision prefix expert_step"}
D=~/msd_v3/engines/$TAG
ONNX=${ONNX_DIR:-$D/onnx}
OUT=${OUT_DIR:-$D/$PREC}; mkdir -p "$OUT"
CALIB=${CALIB_DIR:-$D/calib}
TRTEXEC=/usr/src/tensorrt/bin/trtexec
case $PREC in
  fp32)   FLAGS="--noTF32" ;;
  fp16n)  FLAGS="--fp16" ;;
  fp16st) FLAGS="--stronglyTyped" ;;
  int8q|int8wo) FLAGS="--stronglyTyped" ;;
  int8q32)   FLAGS="--stronglyTyped --noTF32" ;;
  int8q32tf) FLAGS="--stronglyTyped" ;;
  int8best)  FLAGS="--best" ;;
  int8n)     FLAGS="--int8 --fp16 --calib=$CALIB/@S@.cache" ;;
  int8n32)   FLAGS="--int8 --noTF32 --calib=$CALIB/@S@.cache" ;;
  int8n0)    FLAGS="--int8 --fp16" ;;
  *) echo "unknown precision $PREC"; exit 1 ;;
esac
{ date -Is; nvpmodel -q 2>/dev/null | head -2; cat /etc/nv_tegra_release 2>/dev/null | head -1; echo "flags: $FLAGS"; echo "onnx: $ONNX"; } > "$OUT/build_env.txt"
for s in $STAGES; do
  echo "== $(date -Is) build $s ($PREC)"
  SFLAGS=${FLAGS//@S@/$s}
  case $SFLAGS in *--calib=*) [ -s "$CALIB/$s.cache" ] || { echo "FAILED $s: calibration cache $CALIB/$s.cache missing"; continue; } ;; esac
  t0=$(date +%s)
  $TRTEXEC --onnx="$ONNX/$s.onnx" --saveEngine="$OUT/$s.plan" $SFLAGS \
    --memPoolSize=workspace:4096M --profilingVerbosity=detailed \
    --exportLayerInfo="$OUT/$s.layers.json" --skipInference > "$OUT/$s.build.log" 2>&1 \
    && echo "ok $s $(( $(date +%s) - t0 )) s $(du -h "$OUT/$s.plan" | cut -f1)" \
    || { echo "FAILED $s after $(( $(date +%s) - t0 )) s"; tail -n 20 "$OUT/$s.build.log"; }
done
echo "== $(date -Is) done"
