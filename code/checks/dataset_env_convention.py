"""v3 check: do the Part 1 training frames look like what LeRobot's LIBERO env feeds the policy?

Why: Part 1 trains on lerobot/libero_object_image (cameras `image`, `wrist_image`) but evaluates in
LeRobot's LiberoEnv, which renders `image`/`image2`, rotates every frame by 180 degrees
(canonical_observation(flip_images=True)) and builds an 8-D state. The published checkpoint was
trained on lerobot/libero (MP4, `image`/`image2`) and scores ~90% in that env, so lerobot/libero's
convention is known-good. If libero_object_image differs (e.g. not rotated), a policy trained on it
would see upside-down images at evaluation and fail for a reason unrelated to the cache.

How: for the suite's tasks 0..K-1, reset the env with fixed init state 0 and take the processed
observation. Take frame 0 of the first demo of the same task from each dataset. Compare the env
frame with each dataset frame as-is and rotated 180 deg (grayscale Pearson correlation, both
cameras). Also compare 8-D states. Save a side-by-side image grid.
Outputs: JSON summary on stdout + convention.json (with a "verdict") + PNG grid at --out.

2026-12-01 (LIBERO-Spatial final comparison): --suite / --repo_img / --rev_img select the suite and the `_image`
dataset (defaults = the Object check exactly as before; --rev_obj still works as an alias of --rev_img). The verdict
verdict (rule_version 2, review fix 2026-12-01) is decided per dataset and camera OVER THE TASKS, because a real
convention error (a rotated or flipped camera) is systematic while a single task can miss by chance (the env frame is
init state 0 after the env's settle steps, the dataset frame is frame 0 of a different demo):
  PASS when, for BOTH datasets and BOTH cameras, mean(as-is - rot180) >= 0.1 and as-is > rot180 for >= 80% of tasks,
  the main camera's mean as-is correlation >= 0.3, every task is found, and every state has the env's dimension.
  Per-task misses are listed under "warnings" (not a FAIL). --gate: exit 2 unless PASS.
Task lookup (review fix 2026-12-01): each task's first episode comes from the data parquet columns task_index /
frame_index / index (under 1 s), and only that one frame is decoded (the old episode scan decoded ~12.7k video frames
for Spatial in lerobot/libero, whose meta/episodes has no tasks column).
--dataset_only: no env (no simulator, no GPU, no EGL); only the dataset lookups, for CPU dry runs (verdict NO_ENV).
On the 5080 run it through eval/egl_pinned_run.py so the EGL rendering sits on GPU 1 (not the display GPU 0).
Example: V3_EGL_INDEX=0 V3_RENDER_GPU=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -I egl_pinned_run.py \
  dataset_env_convention.py --suite libero_spatial --repo_img lerobot/libero_spatial_image \
  --rev_img d86c0b94922572b3b657e1d1a3d01f0952ddeb46 --tasks 10 --out <dir> --gate
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", type=int, default=3)
ap.add_argument("--out", default=os.path.expanduser("~/msd_v3/results/convention"))
ap.add_argument("--suite", default="libero_object")
ap.add_argument("--repo_img", default="lerobot/libero_object_image")
ap.add_argument("--rev_img", "--rev_obj", dest="rev_img", default="e1e080d7df1d0a359dff5c86c222e047549f447f")
ap.add_argument("--rev_lib", default="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
ap.add_argument("--dataset_only", action="store_true")
ap.add_argument("--gate", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
os.environ.setdefault("MUJOCO_GL", "egl")
IMG_NAME = a.repo_img.split("/")[-1]
MIN_MAIN_CORR, MIN_MARGIN, MIN_FRAC = 0.3, 0.1, 0.8

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from PIL import Image  # noqa: E402

if not a.dataset_only:
    from lerobot.sim.integrations import libero as L  # noqa: E402


def to_hwc_u8(x):
    x = np.asarray(x.detach().cpu() if hasattr(x, "detach") else x)
    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = np.transpose(x, (1, 2, 0))
    if x.dtype != np.uint8:
        x = (np.clip(x, 0, 1) * 255).round().astype(np.uint8) if x.max() <= 1.0 + 1e-6 else x.astype(np.uint8)
    return x


def gray(x):
    return to_hwc_u8(x).astype(np.float32).mean(-1)


def corr(u, v):
    u = u.ravel() - u.mean(); v = v.ravel() - v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def resize(x, hw):
    return np.asarray(Image.fromarray(to_hwc_u8(x)).resize((hw[1], hw[0]), Image.BILINEAR))


from huggingface_hub import snapshot_download  # noqa: E402

# Use the pinned snapshots already in the HF cache (no second download into HF_LEROBOT_HOME).
root_img = snapshot_download(a.repo_img, repo_type="dataset", revision=a.rev_img, local_files_only=True)
root_lib = snapshot_download("lerobot/libero", repo_type="dataset", revision=a.rev_lib, local_files_only=True)
ds_img = LeRobotDataset(a.repo_img, root=root_img, revision=a.rev_img)
ds_lib = LeRobotDataset("lerobot/libero", root=root_lib, revision=a.rev_lib)


def task_strings(ds):
    tasks = ds.meta.tasks
    try:
        return list(tasks.sort_values("task_index").index)
    except Exception:
        return [tasks[k] for k in sorted(tasks)]


def first_rows(ds, root):
    """{task_index: (episode_index, global index of that episode's frame 0)}, the earliest episode per task."""
    import glob
    import pyarrow.parquet as pq
    first = {}
    for f in sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True)):
        t = pq.read_table(f, columns=["index", "episode_index", "frame_index", "task_index"]).to_pandas()
        for r in t[t.frame_index == 0].itertuples():
            k = int(r.task_index)
            if k not in first or int(r.index) < first[k][1]:
                first[k] = (int(r.episode_index), int(r.index))
    return first


def first_frame_for_task(ds, first, text, cams):
    tasks = ds.meta.tasks  # DataFrame indexed by task string (v3) or dict
    try:
        tidx = int(tasks.loc[text, "task_index"])
    except Exception:
        tidx = {v: k for k, v in dict(tasks).items()}.get(text)
    if tidx is None or int(tidx) not in first:
        return None
    ep, gidx = first[int(tidx)]
    item = ds[gidx]
    ok = int(item["task_index"]) == int(tidx) and int(item["episode_index"]) == ep and int(item["frame_index"]) == 0
    assert ok, f"row {gidx}: task/episode/frame mismatch"
    return {c: item[c] for c in cams} | {"state": item["observation.state"], "episode": ep}


first_img, first_lib = first_rows(ds_img, root_img), first_rows(ds_lib, root_lib)
IMG_CAMS = ["observation.images.image", "observation.images.wrist_image"]
LIB_CAMS = ["observation.images.image", "observation.images.image2"]
if a.dataset_only:
    suite, texts = None, task_strings(ds_img)[: a.tasks]
else:
    suite = L._get_suite(a.suite)
    texts = [suite.tasks[t].language for t in range(min(a.tasks, len(suite.tasks)))]

report = {"suite": a.suite, "repo_img": f"{a.repo_img}@{a.rev_img}", "repo_ref": f"lerobot/libero@{a.rev_lib}",
          "dataset_only": a.dataset_only, "tasks": []}
grid_rows = []
for tid, text in enumerate(texts):
    row = {"task_id": tid, "task": text}
    if a.dataset_only:
        env_img = env_wr = env_state = None
    else:
        env = L.LiberoEnv(task_suite=suite, task_id=tid, task_suite_name=a.suite, obs_type="pixels_agent_pos",
                          observation_width=256, observation_height=256, init_states=True, episode_index=0)
        raw, _ = env.reset(seed=0)
        obs = L.canonical_observation(raw)
        env_img = obs.get("observation.images.image"); env_wr = obs.get("observation.images.image2")
        env_state = obs.get("observation.state")
        row["env_keys"] = sorted(obs.keys())
    o = first_frame_for_task(ds_img, first_img, text, IMG_CAMS)
    lb = first_frame_for_task(ds_lib, first_lib, text, LIB_CAMS)
    imgs = [] if a.dataset_only else [to_hwc_u8(env_img), to_hwc_u8(env_wr)]
    for name, d, cams in [(IMG_NAME, o, IMG_CAMS), ("libero", lb, LIB_CAMS)]:
        if d is None:
            row[name] = "task not found"; continue
        r = {"episode": d["episode"]}
        for cam, ref in zip(cams, [env_img, env_wr]):
            if ref is None:
                r[cam.split(".")[-1]] = {"shape": list(to_hwc_u8(d[cam]).shape)}
                imgs.append(resize(d[cam], (256, 256)))
                continue
            x = resize(d[cam], gray(ref).shape)
            r[cam.split(".")[-1]] = {"corr_as_is": round(corr(gray(x), gray(ref)), 3),
                                     "corr_rot180": round(corr(gray(x[::-1, ::-1]), gray(ref)), 3),
                                     "shape": list(to_hwc_u8(d[cam]).shape)}
            imgs.append(x)
        r["state0"] = [round(float(v), 3) for v in np.asarray(d["state"])]
        row[name] = r
    row["env_state0"] = [round(float(v), 3) for v in np.asarray(env_state).ravel()] if env_state is not None else None
    report["tasks"].append(row)
    if imgs:
        grid_rows.append(np.concatenate([resize(i, (256, 256)) for i in imgs], axis=1))
    if not a.dataset_only:
        env.close()


def verdict(rows):
    if a.dataset_only:
        found = all(isinstance(r.get(IMG_NAME), dict) and isinstance(r.get("libero"), dict) for r in rows)
        return {"verdict": "NO_ENV", "all_tasks_found_in_both_datasets": found, "problems": [], "rule_version": 2}
    problems, warnings, state_diff, summary = [], [], [], {}
    if not rows:
        problems.append("no tasks checked")
    for name, cams in [(IMG_NAME, ["image", "wrist_image"]), ("libero", ["image", "image2"])]:
        found = [r for r in rows if isinstance(r.get(name), dict)]
        for r in rows:
            if not isinstance(r.get(name), dict):
                problems.append(f"task {r['task_id']}: {name}: {r.get(name)}")
        for r in found:
            d = r[name]
            if r["env_state0"] is None or len(d["state0"]) != len(r["env_state0"]):
                problems.append(f"task {r['task_id']}: {name} state dim {len(d['state0'])} vs env {r['env_state0'] and len(r['env_state0'])}")
            else:
                state_diff.append(max(abs(u - v) for u, v in zip(d["state0"], r["env_state0"])))
        for i, cam in enumerate(cams):
            if not found:
                continue
            asis = [r[name][cam]["corr_as_is"] for r in found]; rot = [r[name][cam]["corr_rot180"] for r in found]
            margin = float(np.mean([u - v for u, v in zip(asis, rot)])); frac = float(np.mean([u > v for u, v in zip(asis, rot)]))
            summary[f"{name}/{cam}"] = {"mean_as_is": round(float(np.mean(asis)), 3), "mean_rot180": round(float(np.mean(rot)), 3),
                                        "mean_margin": round(margin, 3), "frac_as_is_better": round(frac, 3)}
            if margin < MIN_MARGIN:
                problems.append(f"{name}/{cam}: mean(as-is - rot180) {margin:.3f} < {MIN_MARGIN}")
            if frac < MIN_FRAC:
                problems.append(f"{name}/{cam}: as-is better than rot180 for only {frac:.0%} of tasks (< {MIN_FRAC:.0%})")
            if i == 0 and float(np.mean(asis)) < MIN_MAIN_CORR:
                problems.append(f"{name}/{cam}: mean as-is {np.mean(asis):.3f} < {MIN_MAIN_CORR}")
            for r in found:
                c = r[name][cam]
                if not c["corr_as_is"] >= c["corr_rot180"] + MIN_MARGIN:
                    warnings.append(f"task {r['task_id']}: {name}/{cam} as-is {c['corr_as_is']} not > rot180 {c['corr_rot180']} + {MIN_MARGIN}")
    return {"verdict": "PASS" if not problems else "FAIL", "problems": problems, "warnings": warnings, "summary": summary,
            "state_max_abs_diff_vs_env (info only)": max(state_diff) if state_diff else None, "rule_version": 2,
            "rule": (f"per dataset and camera over tasks: mean(as-is - rot180) >= {MIN_MARGIN} and as-is > rot180 for >= "
                     f"{MIN_FRAC:.0%} of tasks; main camera mean as-is >= {MIN_MAIN_CORR}; every task found; state dim = env")}


report.update(verdict(report["tasks"]))
if grid_rows:
    Image.fromarray(np.concatenate(grid_rows, axis=0)).save(os.path.join(a.out, "convention_grid.png"))
report["grid_columns"] = ([] if a.dataset_only else ["env image", "env image2 (wrist)"]) + [
    f"{IMG_NAME} image", f"{IMG_NAME} wrist_image", "libero image", "libero image2"]
json.dump(report, open(os.path.join(a.out, "convention.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
if a.gate and report["verdict"] != "PASS":
    sys.exit(2)
