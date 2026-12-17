# Reproducing the training results

> **In short:** set up one Linux PC with an NVIDIA GPU, run the same training three ways (no cache, vision cache, deep cache), and compare
> speed, energy and robot success. Sections 1-3 are the short version.

Our machine: RTX 5080 16 GB, Ubuntu 24.04, driver 580.173.02. You need Linux x86_64, an NVIDIA driver 580 or newer with EGL, git, about 60 GB of free disk
for sections 1-3 (our estimate), and Miniconda **at `~/miniconda3`**. No sudo. Run scripts as `bash script.sh` from the repository folder.

Commands marked *(untested path)* were not run in exactly this form: our own PC used two separate environments instead of the links below.

## 1. Set up (about 30 minutes plus downloads)

```bash
mkdir -p ~/msd_v3 ~/msd_smolvla_check
ln -s "$PWD/code" ~/msd_v3/code                                  # our scripts look here
V3_GPU=0 bash envs/5080_setup_env.sh msd_v3_repro                # Python 3.12 + PyTorch + LeRobot e5be0c1, exact versions

# the scripts use two environment names and one LeRobot path; point all three at the new environment (untested path)
ln -s ~/miniconda3/envs/msd_v3_repro ~/miniconda3/envs/msd_smolvla      # used for training
ln -s ~/miniconda3/envs/msd_v3_repro ~/miniconda3/envs/msd_v3           # used for evaluation
ln -s ~/msd_v3/src/lerobot_msd_v3_repro ~/msd_smolvla_check/lerobot

# models and data at fixed revisions (do this before training: the scripts read local files only)
bash envs/download_pinned.sh ~/miniconda3/envs/msd_v3/bin/python smolvla_base libero_object_image
export LIBERO_CONFIG_PATH=~/miniconda3/envs/msd_v3_repro/etc/libero     # without it LIBERO asks a question and waits
```

**If the set-up script stops before its last line says `PASS`:** fix what the message says (if conda asks you to accept its Terms of Service,
run the `conda tos accept` commands it prints). Then delete the half-built environment with
`~/miniconda3/bin/conda env remove -y -n msd_v3_repro` (an error that it does not exist is fine) and run the same line again. Keep the name
`msd_v3_repro`, even if the script says to pick a new one. Do not repeat `ln` lines that already worked.

The scripts use GPU number 1 and settings measured on our PC. **On any other PC, also one with two GPUs, switch them to GPU 0:**

```bash
sed -i 's/CUDA_VISIBLE_DEVICES=1/CUDA_VISIBLE_DEVICES=0/; s/nvidia-smi -i 1/nvidia-smi -i 0/; s/^export V3_EGL_INDEX=0 V3_RENDER_GPU=1$/unset V3_EGL_INDEX/' \
  code/train/train_config*.sh code/eval/part1_5080.sh
```

The first run also downloads the SmolVLM2 tokenizer and the LIBERO 3D assets.

## 2. Short test A: is the cache exact? (a few minutes)

```bash
CUDA_VISIBLE_DEVICES=0 bash ~/msd_v3/code/train/run_equivalence_test.sh ~/miniconda3/envs/msd_smolvla/bin/python 16 obj
```

Look for the line starting `[v3-equiv]`. `cached_rel_l2` is how far the cached gradient is from the uncached one; `noise_floor_rel_l2` is the
rounding noise of bf16 itself. **Expected: `"within_2x_noise_floor": true`.** Only this verdict matters: the two numbers change with the batch size,
the data and the GPU. Ours were 0.0066 against 0.0094 at batch 8 on LIBERO-Object on an RTX 3050 and 0.0036 against 0.0041 at
batch 16 on LIBERO-Spatial. The exit code is always 0, so read the
verdict. This tests the vision cache only.

## 3. Short test B: is a step faster? (about 15 minutes)

```bash
T=~/msd_v3/code/train        # arguments: run name, steps, save every, loader workers, seed
bash $T/train_config1.sh demo_c1 500 500 8 1000      # no cache (plain lerobot-train)
bash $T/train_config2.sh demo_c2 500 500 8 1000      # vision cache
```

**Compare steps per second** in `~/msd_v3/logs/<run>/train.log` (ours: 2.02 against 4.40). Do not compare total time here: the vision cache is built
once (about 6.5 minutes), which only pays off in a full run.

## 4. Full runs

```bash
T=~/msd_v3/code/train        # set again if you opened a new terminal
bash $T/train_config1.sh c1_r1_s1000 20000 2500 8 1000                                        # no cache:     about 166 min
bash $T/train_config2.sh c2_r1_s1000 20000 2500 8 1000                                        # vision cache: about  83 min
V3_LAYER_LANG_SLOTS=max_length V3_LAYER_CACHE_CLEANUP=1 \
bash $T/train_config3.sh c3_r1_s1000 20000 2500 8 1000                                        # deep cache:   about  68 min
```

Repeat with names `_r2_s1001` and `_r3_s1002`, and seeds 1001 and 1002. 
Disk: each full run keeps about 10 GB of checkpoints, and each vision-cache run also leaves its 16.5 GB cache behind; delete it when the run
has finished with `rm -r ~/msd_v3/cache/<run>`. The deep cache needs about 300 GB free (it stops at the start if there is less than 275 GiB).
Use an NVMe SSD.

| Seed 1000, ours | Minutes | Steps per second | GPU energy | GPU memory | Cache size |
|---|---|---|---|---|---|
| no cache | 165.8 | 2.02 | 3.15 MJ | 11.97 GB | - |
| vision cache | 83.2 | 4.40 | 1.44 MJ | 11.65 GB | 16.5 GB |
| deep cache | 68.7 | 5.89 | 0.67 MJ | 5.85 GB | 241 GB |

Output: `~/msd_v3/logs/<run>/` (`meta.txt` start and end, `power.csv` GPU power 10 times a second, `train.log`) and
`~/msd_v3/runs/<run>/checkpoints/`. For the second suite (the first three configurations only) set `V3_SUITE=spatial` both when training and
when testing, start run names with `sp_`, and download `libero_spatial_image`; in section 5 use `R=~/msd_v3/results/part1_spatial` and add
`--prefix sp_` to `configs_vs_c2.py`.

## 5. Test the trained policies and compare

```bash
export LIBERO_CONFIG_PATH=~/miniconda3/envs/msd_v3_repro/etc/libero     # set again in every new terminal, or the test waits forever
bash ~/msd_v3/code/eval/part1_5080.sh 1 c1_r1_s1000 c2_r1_s1000        # 100 episodes per checkpoint, 500 for the last one

R=~/msd_v3/results/part1; PY=~/miniconda3/envs/msd_v3/bin/python; A=~/msd_v3/code/analysis
$PY -I $A/paired.py $R/c2_r1_s1000/step020000_n50/eval_info.json $R/c1_r1_s1000/step020000_n50/eval_info.json --labels c2 c1 --margin 0.03
$PY -I $A/configs_vs_c2.py --root $R --pairs 2:1 3:2                   # all seeds together (needs all nine runs tested)
$PY -I $A/train_cost.py c1_r1_s1000 c2_r1_s1000                        # time and energy
```

Testing takes about 1.7 hours per run: each of the 8 checkpoints is tested, then 500 episodes on the last one. To cut this to about 40
minutes, train with 20000 instead of 2500 as "save every". The `configs_vs_c2.py` line needs all nine runs: first run `part1_5080.sh 1`
with all nine run names (about 15 hours); runs you have not tested are listed as missing.

For the short runs of section 3: `FINAL_STEP=000500 bash ~/msd_v3/code/eval/part1_5080.sh 1 demo_c1 demo_c2`. Then, in the `paired.py` line,
use `demo_c2`, `demo_c1` and `step000500_n50`. Expect low success: 500 steps is far too short to learn the task.

**Expected:** vision cache minus no cache within about 3 points for one seed (ours: -0.4 [-3.5, +2.7]), and +0.1 [-1.6, +1.9] over three seeds.
For seed 1000, `paired.py` also prints `"noninferior_A_vs_B": false`. That is expected and our own files give the same: 500 episodes alone are
too few to rule out a 3-point loss. The main claim uses all three seeds together, where the lower end (-1.6) is inside the margin.

No time to train? `download_pinned.sh ... smolvla_libero`, then `CUDA_VISIBLE_DEVICES=0 bash ~/msd_v3/code/eval/sanity_eval_smolvla_libero.sh`
tests the published policy.

The scripts for the side experiments (other training precisions, more trained layers, other learning rates) are not in this repository.
