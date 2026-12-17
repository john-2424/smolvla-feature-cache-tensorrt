# envs/ · Rebuilding the RTX 5080 environment

> **In one line:** `bash 5080_setup_env.sh my_env` builds a **new** conda env with exactly the packages that trained and
> evaluated every Part 1 run, checks it, and leaves every existing env alone.

## What was captured (read-only, 2026-12-03 ~19:30 EST, from the live desktop)
| Item | Value |
|---|---|
| Machine | 2x RTX 5080 16 GB (sm_120); this project uses **GPU 1 only**; Ubuntu 24.04.4, glibc 2.39, NVIDIA driver 580.173.02 (`nvidia-smi` reports CUDA 13.0) |
| Python | 3.12.16 (conda-forge; `conda-explicit-5080*.txt`) |
| PyTorch | `torch==2.15.0` **from PyPI** (no `direct_url.json`; the PyPI wheel is the CUDA 13.2 build): runtime reports 2.15.0+cu132, CUDA 13.2, cuDNN 9.26 (92600), arch list sm_75 to sm_120. The 580 driver runs the 13.2 wheel through CUDA minor-version compatibility. |
| Key pins | torchvision 0.29.2, transformers 5.22.2, numpy 2.2.6, huggingface_hub 2.5.0 (eval env) / 2.4.0 (training env), MuJoCo 3.3.7, robosuite 1.4.0, hf_libero 0.1.5 |
| LeRobot | 0.7.1, commit `e5be0c16be1df4ae004abb4167842a7456c4cd54`, installed editable. Both checkouts on the 5080 are **clean** (`git status --porcelain` empty). |

## Two envs, two roles
The numbers came from **two** conda envs on the 5080 at the same LeRobot commit:

| Role | Live env | Used for | Requirements | Conda base |
|---|---|---|---|---|
| `train` | `msd_smolvla` | every Part 1 training job (`train/train_config*.sh`) | `requirements-5080-train.txt` (94 pins) | `conda-explicit-5080-train.txt` |
| `all` (default) | `msd_v3` | every Part 1 evaluation (LIBERO + MuJoCo via EGL); holds every package of `train` | `requirements-5080.txt` (145 pins) | `conda-explicit-5080.txt` |

`all` is a superset of `train`. The two differ only by the simulator stack (51 extra packages) and six pins that do not
touch the numerics: charset-normalizer 3.5.3/3.5.2, filelock 4.3.1/4.2.12, huggingface_hub 2.5.0/2.4.0, regex
2026.11.25/2026.11.19, typer 0.29.3/0.29.2 and packaging 26.4/26.3 (`all`/`train`; conda also has libexpat 2.11.0/2.9.0).
Every torch, CUDA, transformers, numpy, accelerate and safetensors pin is the same.

## Use
```bash
bash 5080_setup_env.sh msd_v3_repro            # role all (default)
bash 5080_setup_env.sh msd_v3_train train      # the exact training env
V3_SETUP_DRYRUN=1 bash 5080_setup_env.sh x     # check the preconditions only
```
Variables (no host names, user names or home paths are hard-coded): `MSD_V3_ROOT` (default `$HOME/msd_v3`), `CONDA_EXE`,
`V3_LEROBOT_DIR`, `V3_PIP_INDEX_URL` (default PyPI), `V3_LIBERO_CONFIG_PATH`, `V3_GPU` (default 1), `V3_SKIP_GPU_CHECK=1`,
`V3_CONDA_FALLBACK=1`, `V3_DOWNLOAD=1` (runs `download_pinned.sh` for the pinned Hub models and datasets).

What the script does: preconditions (Linux x86_64, driver >= 580, >= 15 GB free, a new env name) → fresh LeRobot clone at
the commit (must be clean) → `conda create --file conda-explicit-*.txt` → `pip install --no-deps -r requirements-*.txt`
(the exact set, no dependency resolution) → LeRobot editable without deps → `pip check` → **installed set == requirements
file** → LIBERO config in the env's own folder (`<env>/etc/libero`, never `~/.libero`) → version asserts → a < 15 s bf16
matmul on GPU 1 → `logs/<env>_env_manifest.txt` + `logs/<env>_pip_freeze.txt`.

Run every GPU job on the shared desktop after `gpu_preflight.sh`, on GPU 1:
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LIBERO_CONFIG_PATH=<env>/etc/libero <env>/bin/python ...`
(inside the job PyTorch calls this GPU `cuda:0`). For LIBERO evals on this machine the EGL device index differs from the
CUDA one: use `eval/egl_pinned_eval.py` with `V3_EGL_INDEX=0 V3_RENDER_GPU=1` (see that file).

## Known limits
- The VLM backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` is named **without a revision** in SmolVLA's config. The
  5080's Hub cache holds only revision `4cde9d208e19519c36917aa170fffc7e381aa0ad` (its `refs/main`, cached 2026-11-21, before
  the first Part 1 run). Run offline
  (`HF_HUB_OFFLINE=1`) with that snapshot, or download that revision, to get the same tokenizer and config.
- `pip install --no-deps` needs every pinned version to stay on PyPI. If one is yanked, the script stops at that package.
- The LIBERO meshes and textures are not in the `hf_libero` wheel: on first use it downloads them, without a pinned
  revision, to `~/.cache/libero/assets` (shared by every env on the machine). The 5080 runs used the copy already there.
- No sudo is needed. Headless rendering needs the NVIDIA EGL library from the driver (`libEGL_nvidia.so`).
