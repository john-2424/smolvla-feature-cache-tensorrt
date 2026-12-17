# SmolVLA: cached fine-tuning and checked TensorRT deployment on a Jetson Orin NX

SmolVLA is a small robot policy: it looks at camera images, reads an instruction, and moves a robot arm.
Training it wastes time, because a frozen part (the vision encoder) is recomputed at every step. Running it on a small
robot computer is slow. This project does two things:

1. **Cached fine-tuning.** It stores the frozen part's output once, which makes fine-tuning about twice as fast.
2. **Checked deployment.** It compiles the policy for a Jetson Orin NX with TensorRT, and checks that the robot's actions
   stay within a limit set in advance and that the success rate does not drop by more than 3 points.

It extends the open-source project [Hugging Face LeRobot](https://github.com/huggingface/lerobot), which is never edited.

![System overview](results/figures/system_overview.png)

## Main results

All results are in simulation (LIBERO). Intervals are 95%.

| Result | Baseline | This project |
|---|---|---|
| Fine-tuning time, RTX 5080 | 165.9 min | **83.1 min** (2.00x), success +0.13 points [-1.64, +1.91] |
| GPU time per action chunk, Jetson Orin NX | 1,254 ms (the exported model in plain PyTorch, FP32) | **171 ms** (7.3x; 1.9x against the fastest PyTorch version, exploratory) |
| Success after compiling, 2,000 paired episodes | 84.15% | **83.90%** (-0.25 points [-1.41, +0.90]) |
| INT8 | | no benefit: loses 7.5 points [-13.0, -2.6] for 11% less time (exploratory) |

![Speed](results/figures/speed.png)

![Correctness](results/figures/correctness.png)

**How to read the Jetson numbers**

- The Jetson baseline is the exported model run in PyTorch, not stock LeRobot, because LeRobot does not install directly on
  the Jetson. In a container built for this project, stock LeRobot was somewhat faster than this baseline.
- The Jetson results use the published SmolVLA LIBERO checkpoint. The fine-tuning results use this project's own training runs.
- A naive FP16 build is fast but wrong, and raises no error (worst action difference 2.92 against a limit of 0.05). The
  parity check catches it. The strongly typed FP16 build passes (0.0093).

## What is in this repository

```
REPRODUCE_TRAINING.md  the training and cache experiments, step by step (RTX 5080 or similar)
REPRODUCE_JETSON.md    the TensorRT deployment experiments, step by step (Jetson Orin NX)
envs/                  set-up scripts with pinned package versions
code/                  the code (table below)
results/figures/       the three figures above
LICENSE, NOTICE, THIRD_PARTY.md
```

| Folder in `code/` | What it does |
|---|---|
| `cache/`, `train/` | the vision cache and the deep cache; the wrapper around `lerobot-train`; training scripts |
| `export/` | splits SmolVLA into three ONNX graphs and checks them against LeRobot |
| `nx/` | on the Jetson: builds engines, checks parity, serves the policy, logs power |
| `eval/` | simulator tests, on one PC or with the policy on the Jetson |
| `analysis/` | paired statistics, training cost, energy |
| `checks/` | a check of the dataset and simulator conventions |

**Not included:** raw result logs, the scripts of the side experiments (INT8, 15 W mode, robustness tests, other training
precisions), TensorRT engines (tied to one board and TensorRT version), model weights, caches and videos.

## Reproduce on your own hardware

| What | You need | Time | Guide |
|---|---|---|---|
| Short training test: is the cache exact, and is a step faster? | Linux, one NVIDIA GPU with 16 GB | about 1 hour with set-up | [REPRODUCE_TRAINING.md](REPRODUCE_TRAINING.md), sections 1-3 |
| Short Jetson test: the speed-up, and the silent error of naive FP16 | x86 Linux PC with an NVIDIA GPU + Jetson Orin NX (JetPack 6.2) | about half a day with set-up | [REPRODUCE_JETSON.md](REPRODUCE_JETSON.md), sections 1-3 |
| Full training comparison | as above, 300 GB free disk for the deep cache | 1-3 hours per run, 9 runs, plus tests | REPRODUCE_TRAINING.md, sections 4-5 |
| Full robot tests on the Jetson | as above | 1-9 hours per version and task suite | REPRODUCE_JETSON.md, section 4 |

Times will differ on other GPUs. Success rates of repeated training runs differed by about 1 to 2.5 points for the main
versions, so compare intervals, not single numbers.

## What it builds on

- **Baseline:** LeRobot `main` at commit `e5be0c16be1df4ae004abb4167842a7456c4cd54` (2026-11-21; version string 0.7.1, not a
  tagged release). Two Python files here adapt LeRobot code; they say so at the top (details in `THIRD_PARTY.md`).
- **Models and data:** downloaded at fixed revisions by `envs/download_pinned.sh`.

## Things to know

- **Paths.** The scripts expect `~/msd_v3` and `~/miniconda3`. The guides show the links to make. GPU number 1 is hard-coded
  in the training scripts; the training guide has a one-line fix.
- **Machine names** are placeholders: `H_5080`, `H_WS` and `H_NX`. Put yours in `~/.config/msd_v3/hosts.env`
  (template: `envs/hosts.env.example`).
- **Network.** The policy server on the Jetson listens on TCP port 5555 without a password. Use it on a trusted network only.
- **Limits.** Simulation only, no real robot. Energy is the GPU board (training) or the Jetson module (deployment), not the wall.
- The guides were written from the project's scripts and logs; the whole sequence was not re-run on a fresh machine.

## Licence

Apache-2.0 (`LICENSE`); third-party parts and citations in `THIRD_PARTY.md`.
