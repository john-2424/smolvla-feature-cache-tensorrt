# Third-party software, models and data

> **ELI5.** Our code stands on other people's work: the LeRobot library, the SmolVLA model, the LIBERO and LIBERO-Plus benchmarks, the MuJoCo simulator, and NVIDIA's tools. This page lists each one, its licence, the exact version we used, and whether any of it is inside this repository (almost nothing is: we download it at pinned versions instead).

Licences were read on 2026-12-03 (EST) from each project's own page: the GitHub licence API / `LICENSE` file at the pinned tag or commit, the PyPI metadata of the pinned version, or the Hugging Face Hub card at the pinned revision. Pins come from `envs/` (`5080_setup_env.sh`, `download_pinned.sh`, `ws_setup_*_env.sh` and the pip freezes).

## 1. Code included in this repository that is adapted from others

| Our file | Adapted from | Licence | Notice |
|---|---|---|---|
| `code/export/smolvla_stages.py` | LeRobot `src/lerobot/policies/smolvla/smolvlm_with_expert.py` (`apply_rope`, `eager_attention_forward`, `embed_image`, `forward_attn_layer`, `forward_cross_attn_layer`) and `modeling_smolvla.py` (`prepare_images`, `embed_prefix`, `embed_suffix`, `sample_actions`, `denoise_step`), plus `common/flow_matching.py` (`euler_integrate`, simplified), at commit `e5be0c16be1df4ae004abb4167842a7456c4cd54` | Apache-2.0, Copyright 2025 The HuggingFace Inc. team | file header + `NOTICE` |
| `code/cache/layer_cache.py` | the same commit: `forward_cross_attn_layer` and `SmolVLMWithExpertModel.forward` of `smolvlm_with_expert.py` (upstream line numbers are cited in the code comments) | Apache-2.0, as above | file header + `NOTICE` |

What was changed is stated in the header of each file. No other third-party source code is vendored.

## 2. Used but not included (installed or downloaded at pinned versions)

| Component | Version / pin we used | Licence (where read) | Included here? |
|---|---|---|---|
| **LeRobot** (`huggingface/lerobot`) | `main` @ `e5be0c16be1df4ae004abb4167842a7456c4cd54` (package version string 0.7.1; no release tag), installed editable and never modified | Apache-2.0 (GitHub licence API; `LICENSE` at the commit) | no (only the adapted functions in §1) |
| **SmolVLA base weights** `lerobot/smolvla_base` | Hub revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` | apache-2.0 (Hub card at that revision) | no |
| **SmolVLA LIBERO weights** `lerobot/smolvla_libero` | Hub revision `a24f1f380461b665158d52acd140152c79e8b36d` | apache-2.0 (Hub card at that revision) | no |
| **SmolVLM2-500M-Video-Instruct** (`HuggingFaceTB/…`, the VLM backbone SmolVLA is built on) | as loaded by LeRobot at the commit above | apache-2.0 (Hub card) | no |
| **LIBERO datasets in LeRobot format** `lerobot/libero`, `lerobot/libero_object_image`, `lerobot/libero_spatial_image` | revisions `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`, `e1e080d7df1d0a359dff5c86c222e047549f447f`, `d86c0b94922572b3b657e1d1a3d01f0952ddeb46` | apache-2.0 (Hub cards at those revisions) | no |
| **LIBERO** benchmark (`Lifelong-Robot-Learning/LIBERO`), used through the `hf_libero` package | `hf_libero==0.1.5` (from `huggingface/LIBERO`) | MIT (LIBERO `LICENSE`; `hf_libero` PyPI metadata: MIT) | no |
| **MuJoCo** | 3.3.7 (≥ 3.4.0 breaks a LIBERO-Spatial task; see `envs/5080_setup_env.sh`) | Apache-2.0 (`LICENSE` at tag 3.3.7; PyPI metadata) | no |
| **robosuite** | 1.4.0 | MIT (`LICENSE` at tag v1.4.0; it notes that it contains parts of MuJoCo under Apache-2.0) | no |
| **TensorRT 10.3 / JetPack 6.2.x / CUDA** on the Jetson Orin NX; TensorRT, cuDNN and CUDA wheels on the workstation | see `envs/nx_setup_env.sh` | NVIDIA proprietary licences (SLA / EULA) | **no binaries and no engines** are shipped; engines are rebuilt with `code/nx/build_engines.sh` |
| PyTorch, transformers, ONNX, ONNX Runtime, NumPy, matplotlib and the other Python packages | exact versions in `envs/requirements-*.txt` | their own (BSD-3-Clause, Apache-2.0, MIT, …) | no |

Cross-checks we ran against other public exporters (`smolvla-edge`, `smolvla-jetson-onnx`, `Efficient-SmolVLA`) used isolated copies only; nothing from them is included here.

## 3. Please cite

- **LeRobot.** Cadene et al., *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch*, https://github.com/huggingface/lerobot, 2024; and *LeRobot: An Open-Source Library for End-to-End Robot Learning*, ICLR 2026, arXiv:2602.22818 (both as requested in the LeRobot README at the commit above).
- **SmolVLA.** *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*, arXiv:2506.01844 (linked from the `lerobot/smolvla_base` model card).
- **LIBERO.** *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, arXiv:2306.03310.
- **MuJoCo** and **robosuite**: as requested by their projects (https://github.com/google-deepmind/mujoco, https://github.com/ARISE-Initiative/robosuite).

(arXiv titles were checked against the arXiv API on 2026-12-03.)
