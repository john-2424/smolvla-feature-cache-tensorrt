# Reproducing the Jetson results

> **In short:** a Linux PC turns the policy into three ONNX graphs; the Jetson compiles them with TensorRT; a check compares the robot's actions
> before and after; then the PC runs the simulator while the Jetson decides the actions. Sections 1-3 are the short version.

- **PC:** x86 Linux, NVIDIA GPU with EGL, Miniconda **at `~/miniconda3`**. We used an RTX 3050.
- **Jetson:** Orin NX 16 GB, JetPack 6.2 (L4T R36.5.2), TensorRT 10.3 with `/usr/src/tensorrt/bin/trtexec`, power mode MAXN.
- **ssh without a password** from the PC to the Jetson **and to itself**, because the script in section 4 logs in to both. `H_NX` below is
  `user@address` of your Jetson (an IP address, not an ssh nickname); type `H_NX=user@address` first. Once, on the PC: `sudo apt install openssh-server`, then `ssh-keygen`
  (only if you have no key yet), then `ssh-copy-id "$H_NX"` and `ssh-copy-id "$USER@localhost"`. Test:
  `ssh -o BatchMode=yes "$USER@localhost" true && ssh -o BatchMode=yes "$H_NX" true && echo OK` must print `OK`.
- **One PC for both guides?** Do the training guide first. Then skip copying `code/` on the PC and skip `ws_setup_eval_env.sh`: the link and the
  `msd_v3` environment already exist. Before section 1, run instead:
  `ln -s ~/msd_v3/src/lerobot_msd_v3_repro ~/msd_v3/src/lerobot; unset LIBERO_CONFIG_PATH`.

These steps are written from our scripts and logs; the whole sequence was not re-run on a fresh machine.

## 1. Set up

Copy `code/` and `envs/` into `~/msd_v3/` **on both machines**, then:

```bash
# ---- on the PC, in this order
cd ~/msd_v3
mkdir -p ~/.config/msd_v3 && cp -n envs/hosts.env.example ~/.config/msd_v3/hosts.env
nano ~/.config/msd_v3/hosts.env        # change the H_NX line to your Jetson, and the H_WS line to your own user@localhost
. ~/.config/msd_v3/hosts.env           # sets $H_NX; repeat this line in every new terminal on the PC
bash envs/ws_setup_eval_env.sh                                                   # simulator environment, msd_v3
~/miniconda3/envs/msd_v3/bin/pip install pyzmq==27.3.0 transformers==5.22.2 torch==2.15.0 torchvision==0.29.2
~/miniconda3/envs/msd_v3/bin/python -c "from libero.libero import benchmark"     # LIBERO asks a question once: answer N
bash envs/ws_setup_export_env.sh                                                 # export environment, msd_export
~/miniconda3/envs/msd_export/bin/pip install onnxruntime==1.32.0 onnx==1.23.2 onnxscript==0.7.2 transformers==5.22.2
bash envs/download_pinned.sh ~/miniconda3/envs/msd_export/bin/python smolvla_libero libero

# ---- on the Jetson (no sudo)
cd ~/msd_v3
bash envs/nx_setup_env.sh                                                        # its last check fails: libcudss is missing; fixed next
V=~/msd_v3/venv; $V/bin/pip install "nvidia-cudss-cu12<0.8" onnx==1.23.2 pyzmq==27.3.0
$V/bin/pip uninstall -y nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12                # these are for servers and break the Jetson
echo 'export LD_LIBRARY_PATH=$HOME/msd_v3/venv/lib/python3.10/site-packages/nvidia/cu12/lib:${LD_LIBRARY_PATH:-}' > ~/msd_v3/env.sh
```

## 2. Export the three graphs (PC)

```bash
PYX=~/miniconda3/envs/msd_export/bin/python; cd ~/msd_v3/code/export
$PYX test_stage_parity.py --frames 3                                             # our three stages against LeRobot: about 1.4e-6 (limit 1e-4)
$PYX export_onnx.py --tag smolvla_libero_fp32 --frames 4
$PYX export_onnx.py --tag smolvla_libero_fp16 --precision fp16 --device cuda --skip_ort --skip_pt2 --frames 1
# PyTorch baselines for the Jetson
$PYX export_onnx.py --tag smolvla_libero_fp32_cudapt2 --device cuda --skip_ort --frames 1
$PYX export_onnx.py --tag smolvla_libero_native_cudapt2 --precision native --device cuda --skip_ort --frames 1

# copy to the Jetson
E=~/msd_v3/export; N="$H_NX:msd_v3/engines"
ssh "$H_NX" 'cd ~/msd_v3 && mkdir -p engines/smolvla_libero_fp32/{onnx,bundles,torch_programs_cuda} engines/smolvla_libero_fp16/onnx engines/smolvla_libero_native/torch_programs_cuda'
rsync -a $E/smolvla_libero_fp32/*.onnx*         $N/smolvla_libero_fp32/onnx/
rsync -a $E/smolvla_libero_fp32/bundles/        $N/smolvla_libero_fp32/bundles/
rsync -a $E/smolvla_libero_fp16/*.onnx*         $N/smolvla_libero_fp16/onnx/
rsync -a $E/smolvla_libero_fp32_cudapt2/*.pt2   $N/smolvla_libero_fp32/torch_programs_cuda/
rsync -a $E/smolvla_libero_native_cudapt2/*.pt2 $N/smolvla_libero_native/torch_programs_cuda/
```

## 3. Build the engines and check them (Jetson, about 30 minutes)

```bash
cd ~/msd_v3 && source env.sh; G=engines
bash code/nx/build_engines.sh smolvla_libero_fp32 fp32      # TensorRT FP32
bash code/nx/build_engines.sh smolvla_libero_fp16 fp16st    # TensorRT FP16, strongly typed
bash code/nx/build_engines.sh smolvla_libero_fp32 fp16n     # TensorRT FP16, naive
# each build must print three lines that start with ok; if you see FAILED, read engines/<name>/<precision>/<stage>.build.log

H="venv/bin/python code/nx/parity_harness.py --bundles $G/smolvla_libero_fp32/bundles"
$H --engines $G/smolvla_libero_fp32/fp32   --label fp32_maxn               --gate fp32
$H --engines $G/smolvla_libero_fp16/fp16st --label fp16_stronglytyped_maxn --gate reduced
$H --engines $G/smolvla_libero_fp32/fp16n  --label fp16naive_maxn          --gate reduced
$H --backend torch --engines $G/smolvla_libero_fp32/torch_programs_cuda --label torch_fp32_maxn --gate fp32
```

Results go to `<engines>/parity_<label>.json`. The script exits 0 even when an engine fails, so read `"pass"`.

| Engine | Worst action difference | Time per chunk in this check | Passes? |
|---|---|---|---|
| PyTorch FP32 (baseline) | 4.6e-6 | 1,290 ms | yes |
| TensorRT FP32 | 4.4e-6 | 602 ms | yes |
| **TensorRT FP16, strongly typed** | **0.0093** | **170 ms** | **yes** (limit 0.05) |
| TensorRT FP16, naive | 2.92 | 150 ms | **no**, and it raises no error |

This table is the short test: the speed-up, and the silent failure that the check catches. (The 1,254 ms in the README comes from the long robot tests.)

## 4. Robot test in simulation

```bash
# on the PC; the last number is episodes per task (10 tasks), so 10 = 100 episodes
bash ~/msd_v3/code/eval/run_arms.sh "$H_NX" "$USER@localhost" "libero_object" "trt_fp16 torch_fp32" 10
```

Versions: `trt_fp16`, `trt_fp32`, `torch_fp32`, `torch_bf16`. Leave out the last number for 500 episodes. On LIBERO-Object, 500 episodes take
about 1 hour (TensorRT FP16), 2.4 h (TensorRT FP32), 3.7 h (PyTorch bf16) or 4.5 h (PyTorch FP32). Before repeating a test, move its old folder
in `~/msd_v3/results/closed_loop/` and the Jetson's `~/msd_v3/logs/arms/` files away, because finished tests are skipped and logs are appended.

```bash
# compare two versions (PC)
cd ~/msd_v3/results/closed_loop
python3 -I ~/msd_v3/code/analysis/paired.py trt_fp16/libero_object/run_*/eval_info.json torch_fp32/libero_object/run_*/eval_info.json --labels trt_fp16 torch_fp32 --margin 0.03
# energy (Jetson)
cd ~/msd_v3 && python3 code/analysis/arm_energy.py logs/arms/power_trt_fp16_libero_object.csv logs/arms/requests_trt_fp16_libero_object.jsonl --episodes 100
```

The scripts for the side experiments (INT8, 15 W mode, robustness tests) are not in this repository.
