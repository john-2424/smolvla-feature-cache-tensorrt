#!/usr/bin/env bash
# v3 · Recreate the RTX 5080 (sm_120) environment from scratch, into a NEW conda env, with the exact pins of the
# env that produced the Part 1 numbers. Captured read-only from the live desktop on 2026-12-03 (envs/README.md).
#
#   Python 3.12.16 (conda-forge, explicit spec) · torch 2.15.0 (PyPI wheel; reports 2.15.0+cu132, CUDA 13.2, cuDNN 9.26)
#   torchvision 0.29.2 · transformers 5.22.2 · LeRobot 0.7.1 at commit e5be0c16be1df4ae004abb4167842a7456c4cd54 (editable)
#   role "all" adds the simulator stack: MuJoCo 3.3.7 (pin: >= 3.4.0 breaks LIBERO-Spatial task 5, lerobot#4390),
#   hf_libero 0.1.5, robosuite 1.4.0
#
# Usage:  bash 5080_setup_env.sh [env_name] [role]
#   env_name  default msd_v3_repro. Must NOT exist yet; the script never modifies an existing env.
#   role      all   (default) = the evaluation env (requirements-5080.txt); a superset of the training env's packages
#             train           = the exact training env (requirements-5080-train.txt; no simulator). It differs from
#                               "all" only by missing packages and 5 non-numerical pins (README "Two envs").
# Variables (all optional; no host names, user names or absolute home paths are hard-coded):
#   MSD_V3_ROOT            project root                        (default $HOME/msd_v3)
#   CONDA_EXE              conda binary                        (default: `command -v conda`, else $HOME/miniconda3/bin/conda)
#   V3_LEROBOT_DIR         LeRobot checkout for this env       (default $MSD_V3_ROOT/src/lerobot_<env_name>)
#   V3_PIP_INDEX_URL       wheel index                         (default https://pypi.org/simple = where torch 2.15.0 came from)
#   V3_LIBERO_CONFIG_PATH  LIBERO config dir for this env      (default <env prefix>/etc/libero; never ~/.libero)
#   V3_GPU                 nvidia-smi index for the GPU check  (default 1: this project uses GPU 1 only)
#   V3_SKIP_GPU_CHECK=1    skip the (< 15 s) CUDA check, e.g. to build while the GPU is busy
#   V3_CONDA_FALLBACK=1    if the explicit conda spec cannot be fetched, create python=3.12.16 from conda-forge instead
#   V3_DOWNLOAD=1          afterwards fetch the pinned Hub artefacts with download_pinned.sh (next to this script)
#   V3_SETUP_DRYRUN=1      check the preconditions only and print the plan; changes nothing
# Exit: 0 = env built and every check passed; non-zero = stop (the log says which check).
# Needs: Linux x86_64, NVIDIA driver >= 580 (CUDA 13.x wheels), git, conda, ~10 GB disk, network. No sudo.
set -euo pipefail

NAME=${1:-msd_v3_repro}
ROLE=${2:-all}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${MSD_V3_ROOT:-$HOME/msd_v3}
CONDA=${CONDA_EXE:-$(command -v conda || echo "$HOME/miniconda3/bin/conda")}
LEROBOT_URL=https://github.com/huggingface/lerobot.git
LEROBOT_COMMIT=e5be0c16be1df4ae004abb4167842a7456c4cd54
LEROBOT_DIR=${V3_LEROBOT_DIR:-$ROOT/src/lerobot_$NAME}
IDX=${V3_PIP_INDEX_URL:-https://pypi.org/simple}
GPU=${V3_GPU:-1}
case "$ROLE" in
  all)   REQ=$HERE/requirements-5080.txt;       CSPEC=$HERE/conda-explicit-5080.txt;;
  train) REQ=$HERE/requirements-5080-train.txt; CSPEC=$HERE/conda-explicit-5080-train.txt;;
  *) echo "role must be all or train (got $ROLE)"; exit 2;;
esac
mkdir -p "$ROOT/logs" "$ROOT/src"
MAN=$ROOT/logs/${NAME}_env_manifest.txt
log() { echo "== $(date -Is) $*"; }
die() { echo "!! $(date -Is) FAIL: $*" >&2; exit 1; }

log "5080_setup_env.sh start: env=$NAME role=$ROLE"
# ---- 0. preconditions (read-only) ------------------------------------------------------------------------------
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || die "Linux x86_64 only (the pinned wheels are manylinux x86_64)"
[ -x "$CONDA" ] || die "conda not found (set CONDA_EXE)"
command -v git >/dev/null || die "git not found"
[ -f "$REQ" ] && [ -f "$CSPEC" ] || die "missing $REQ or $CSPEC next to this script"
case "$NAME" in msd_v3|msd_smolvla|msd_export|msd_int8|msd_lplus|base) die "refusing a name used by a live project env: $NAME";; esac
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || die "env name must be [A-Za-z0-9_.-]+"
if "$CONDA" env list | awk '{print $1}' | grep -qx "$NAME"; then die "conda env $NAME already exists; pick a new name (this script never touches an existing env)"; fi
if command -v nvidia-smi >/dev/null; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
  [ "${DRV%%.*}" -ge 580 ] 2>/dev/null || die "NVIDIA driver $DRV < 580: the CUDA 13.2 wheels need a 580+ driver"
  log "driver $DRV"
else
  [ "${V3_SKIP_GPU_CHECK:-0}" = 1 ] || die "nvidia-smi not found (set V3_SKIP_GPU_CHECK=1 to build without a GPU)"
  DRV=none
fi
[ "$ROLE" = train ] || ldconfig -p 2>/dev/null | grep -q 'libEGL_nvidia' \
  || echo "!! warning: libEGL_nvidia not found by ldconfig; headless LIBERO rendering (MUJOCO_GL=egl) needs the NVIDIA EGL library"
FREE_GB=$(df -Pk "$ROOT" | awk 'NR==2{print int($4/1048576)}')
[ "$FREE_GB" -ge 15 ] || die "only $FREE_GB GB free under $ROOT (need >= 15: env ~8 GB + build cache)"
if [ "${V3_SETUP_DRYRUN:-0}" = 1 ]; then
  log "DRY RUN: preconditions OK (driver $DRV, $FREE_GB GB free). Would clone lerobot@$LEROBOT_COMMIT into $LEROBOT_DIR,"
  log "  create conda env $NAME from $(basename "$CSPEC"), pip install --no-deps -r $(basename "$REQ") from $IDX. Nothing changed."
  exit 0
fi

# ---- 1. LeRobot at the pinned commit (a fresh clone per env; an existing dir must already be clean at the commit) ----
if [ -d "$LEROBOT_DIR/.git" ]; then
  log "reusing $LEROBOT_DIR"
else
  [ -e "$LEROBOT_DIR" ] && die "$LEROBOT_DIR exists but is not a git checkout"
  git clone --quiet "$LEROBOT_URL" "$LEROBOT_DIR"
  git -C "$LEROBOT_DIR" checkout --quiet --detach "$LEROBOT_COMMIT"
fi
HEAD=$(git -C "$LEROBOT_DIR" rev-parse HEAD)
[ "$HEAD" = "$LEROBOT_COMMIT" ] || die "$LEROBOT_DIR is at $HEAD, expected $LEROBOT_COMMIT (check it out by hand; not changed here)"
[ -z "$(git -C "$LEROBOT_DIR" status --porcelain)" ] || die "$LEROBOT_DIR has local changes; the baseline must be unmodified"
log "lerobot $HEAD clean"

# ---- 2. conda base: the explicit conda-forge spec (python 3.12.16 and its libs) --------------------------------
if ! "$CONDA" create -y -q -n "$NAME" --file "$CSPEC"; then
  [ "${V3_CONDA_FALLBACK:-0}" = 1 ] || die "conda create from $CSPEC failed (set V3_CONDA_FALLBACK=1 to use python=3.12.16 from conda-forge)"
  log "explicit spec failed; FALLBACK python=3.12.16 conda-forge (recorded in the manifest)"
  "$CONDA" create -y -q -n "$NAME" --override-channels -c conda-forge python=3.12.16
  echo "conda_fallback=1" >> "$MAN.tmp"
fi
PREFIX=$("$CONDA" env list | awk -v n="$NAME" '$1==n{print $NF}')
PY=$PREFIX/bin/python
[ -x "$PY" ] || die "no python at $PY"
"$PY" -c 'import sys; assert sys.version_info[:3] == (3, 12, 16), sys.version' || die "python is not 3.12.16"

# ---- 3. pip: exact pinned set, no dependency resolution (--no-deps), then LeRobot editable without deps ---------
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export CMAKE_POLICY_VERSION_MINIMUM=3.5      # sdist builds with old CMake minimums (same as ws_setup_eval_env.sh)
"$PY" -m pip install -q --index-url "$IDX" "pip==26.3"
"$PY" -m pip install --no-deps --index-url "$IDX" -r "$REQ"
"$PY" -m pip install -q --no-deps --no-build-isolation -e "$LEROBOT_DIR" 2>/dev/null \
  || "$PY" -m pip install -q --no-deps --index-url "$IDX" -e "$LEROBOT_DIR"
"$PY" -m pip check || die "pip check reports broken requirements"

# ---- 4. the installed set must equal the requirements file (names normalised; the editable lerobot line excluded) ---
FREEZE=$ROOT/logs/${NAME}_pip_freeze.txt
"$PY" -m pip freeze > "$FREEZE"
"$PY" -I - "$REQ" "$FREEZE" <<'EOF' || die "installed set differs from the requirements file (see above)"
import re, sys
def load(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if not l or l.startswith("#") or l.startswith("-e ") or "egg=lerobot" in l: continue
        if " @ " in l:  # conda-forge 'packaging @ file://' style lines: compare the name only
            out[re.sub(r"[-_.]+", "-", l.split(" @ ")[0]).lower()] = "@"; continue
        n, v = l.split("==", 1); out[re.sub(r"[-_.]+", "-", n).lower()] = v
    return out
want, got = load(sys.argv[1]), load(sys.argv[2])
bad = {k: (want.get(k), got.get(k)) for k in set(want) | set(got)
       if want.get(k) != got.get(k) and not (got.get(k) == "@" and k in want)}
for k, (w, g) in sorted(bad.items()): print(f"  {k}: wanted {w}, installed {g}")
print(f"freeze check: {len(want)} pinned, {len(got)} installed, {len(bad)} differences")
sys.exit(1 if bad else 0)
EOF

# ---- 5. LIBERO config (role all): a per-env config dir, so ~/.libero (used by the live envs) is never read or written ---
LCFG=""
if [ "$ROLE" = all ]; then
  LCFG=${V3_LIBERO_CONFIG_PATH:-$PREFIX/etc/libero}
  mkdir -p "$LCFG"
  if [ ! -f "$LCFG/config.yaml" ]; then
    # same keys and paths as libero.libero.get_default_path_dict(); written without importing libero.libero, whose import
    # asks an interactive question when the config file is missing
    "$PY" -I - "$LCFG/config.yaml" <<'EOF'
import importlib.util, os, sys, yaml
spec = importlib.util.find_spec("libero")
root = os.path.join(list(spec.submodule_search_locations)[0], "libero")
assert os.path.isfile(os.path.join(root, "__init__.py")), root
d = {"benchmark_root": root, "bddl_files": os.path.join(root, "./bddl_files"), "init_states": os.path.join(root, "./init_files"),
     "datasets": os.path.join(root, "../datasets"), "assets": os.path.join(root, "./assets")}
yaml.safe_dump(d, open(sys.argv[1], "w"))
print("libero config", sys.argv[1])
EOF
  fi
  # set on `conda activate`; scripts that call $PY directly must export LIBERO_CONFIG_PATH themselves
  "$CONDA" env config vars set -n "$NAME" LIBERO_CONFIG_PATH="$LCFG" >/dev/null
fi

# ---- 6. import + version asserts (CPU), then a < 15 s CUDA check on GPU $GPU (PCI order = nvidia-smi order) --------
VERS=$(env LIBERO_CONFIG_PATH="$LCFG" CUDA_VISIBLE_DEVICES="" "$PY" -I - "$ROLE" "$LEROBOT_DIR" <<'EOF'
import os, sys
role, lrdir = sys.argv[1], os.path.realpath(sys.argv[2])
import torch, torchvision, transformers, lerobot, numpy
exp = {"torch": (torch.__version__, "2.15.0+cu132"), "torch.cuda": (torch.version.cuda, "13.2"),
       "cudnn": (torch.backends.cudnn.version(), 92600), "torchvision": (torchvision.__version__, "0.29.2+cu132"),
       "transformers": (transformers.__version__, "5.22.2"), "lerobot": (lerobot.__version__, "0.7.1"), "numpy": (numpy.__version__, "2.2.6")}
assert "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
assert os.path.realpath(lerobot.__file__).startswith(lrdir), (lerobot.__file__, lrdir)
import lerobot.policies.smolvla.modeling_smolvla  # noqa: F401  (the policy class imports)
import lerobot.scripts.lerobot_train              # noqa: F401
if role == "all":
    import mujoco, robosuite
    exp["mujoco"] = (mujoco.__version__, "3.3.7"); exp["robosuite"] = (robosuite.__version__, "1.4.0")
    import lerobot.scripts.lerobot_eval           # noqa: F401
    from libero.libero import benchmark           # needs LIBERO_CONFIG_PATH (set above)
    assert "libero_object" in benchmark.get_benchmark_dict()
bad = {k: v for k, v in exp.items() if v[0] != v[1]}
assert not bad, f"version mismatch (got, expected): {bad}"
print(" ".join(f"{k}={v[0]}" for k, v in exp.items()))
EOF
) || die "import/version check failed"
log "versions: $VERS"
GPUCHK=skipped
if [ "${V3_SKIP_GPU_CHECK:-0}" != 1 ]; then
  GPUCHK=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU "$PY" -I - <<'EOF'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "CUDA not available or more than one GPU visible"
cap = torch.cuda.get_device_capability(0)
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16); b = (a @ a).float()
torch.cuda.synchronize(); assert torch.isfinite(b).all()
print(f"{torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]} bf16_matmul=ok")
EOF
) || die "CUDA check on GPU $GPU failed"
  log "gpu: $GPUCHK"
fi

# ---- 7. manifest (no host names, user names or home paths) -------------------------------------------------------
{ if [ -f "$MAN.tmp" ]; then cat "$MAN.tmp"; fi
  echo "env=$NAME role=$ROLE built=$(date -Is)"
  echo "lerobot=$LEROBOT_COMMIT clean=yes"
  echo "versions: $VERS"
  echo "gpu_check: $GPUCHK driver=$DRV"
  echo "requirements_sha256=$(sha256sum "$REQ" | cut -d' ' -f1) conda_spec_sha256=$(sha256sum "$CSPEC" | cut -d' ' -f1)"
  echo "freeze_sha256=$(sha256sum "$FREEZE" | cut -d' ' -f1)"
  if [ -n "$LCFG" ]; then echo "LIBERO_CONFIG_PATH=${LCFG/#$PREFIX/<env prefix>}"; fi
} | sed -e "s#$HOME#~#g" > "$MAN"
rm -f "$MAN.tmp"
log "manifest written (logs/${NAME}_env_manifest.txt)"

if [ "${V3_DOWNLOAD:-0}" = 1 ]; then
  [ -f "$HERE/download_pinned.sh" ] || die "V3_DOWNLOAD=1 but download_pinned.sh is not next to this script"
  bash "$HERE/download_pinned.sh" "$PY"
fi
echo "Python of the new env: <conda base>/envs/$NAME/bin/python. Run GPU jobs only after gpu_preflight.sh, on GPU 1:"
echo "  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ${LCFG:+LIBERO_CONFIG_PATH=<env prefix>/etc/libero }<env prefix>/bin/python ..."
log "5080_setup_env.sh done: env=$NAME role=$ROLE PASS"
