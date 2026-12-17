"""v3 · Policy server on the Orin NX: one ZMQ REQ/REP request per action chunk.

Request (msgpack-free, numpy .npz bytes; no pickle):
  pixels_u8 (2,256,256,3) uint8   camera1, camera2 as the env renders them after LeRobot's rotation
  lang_tokens (1,48) int64, lang_mask (1,48) bool, state (1,32) float32 (normalised + padded)
  noise (1,50,32) float32          chosen by the client so paired arms share it
Reply: chunk (1,50,32) float32 (normalised), compute_ms, per-stage ms, server timestamps.
Backends: trt (three TensorRT engines) | torch (the exported stage programs, eager PyTorch on the NX).
"""
import argparse, io, json, os, sys, time

import numpy as np
import torch
import zmq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["trt", "torch"], required=True)
ap.add_argument("--engines", help="dir with vision.plan prefix.plan expert_step.plan (trt)")
ap.add_argument("--programs", help="dir with vision.pt2 prefix.pt2 expert_step.pt2 (torch)")
ap.add_argument("--arm", required=True, help="arm label; every request must carry the same label (guard against mislabelled data)")
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--log", default=os.path.expanduser("~/msd_v3/logs/server_requests.jsonl"))
a = ap.parse_args()

if a.backend == "trt":
    from trt_runtime import Engine, SmolVLARuntime
    E = {n: Engine(os.path.join(a.engines, f"{n}.plan")) for n in ["vision", "prefix", "expert_step"]}
    rt = SmolVLARuntime(E["vision"], E["prefix"], E["expert_step"])

    def infer(pix, lt, lm, st, nz, timing):
        return rt.chunk(pix, lt, lm, st, nz, timing=timing)
else:
    from trt_runtime import sinusoid
    _eps = {n: torch.export.load(os.path.join(a.programs, f"{n}.pt2")) for n in ["vision", "prefix", "expert_step"]}
    _dt = {n: [x.dtype for x in e.example_inputs[0]] for n, e in _eps.items()}
    _mods = {n: e.module().to("cuda") for n, e in _eps.items()}
    progs = {n: (lambda m, d: (lambda *xs: m(*[x.to(t) for x, t in zip(xs, d)])))(_mods[n], _dt[n]) for n in _mods}
    times = [1.0 - 0.1 * k for k in range(10)]
    temb = [sinusoid(t, 720) for t in times]

    @torch.no_grad()
    def infer(pix, lt, lm, st, nz, timing):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        with torch.autocast("cuda", enabled=False):  # dtypes are baked into the exported programs
            ev[0].record(); img = progs["vision"](pix.cuda())
            ev[1].record(); K, V, pad = progs["prefix"](img, lt.cuda(), lm.cuda(), st.cuda())
            ev[2].record(); x = nz.cuda().float()
            for k in range(10):
                x = x + (-0.1) * progs["expert_step"](x, temb[k], K, V, pad).float()
            ev[3].record()
        torch.cuda.synchronize()
        timing.update(vision_ms=ev[0].elapsed_time(ev[1]), prefix_ms=ev[1].elapsed_time(ev[2]),
                      expert10_ms=ev[2].elapsed_time(ev[3]), chunk_ms=ev[0].elapsed_time(ev[3]))
        return x

ctx = zmq.Context()
sock = ctx.socket(zmq.REP)
sock.bind(f"tcp://0.0.0.0:{a.port}")
os.makedirs(os.path.dirname(a.log), exist_ok=True)
logf = open(a.log, "a")
print(f"[server] {a.backend} arm={a.arm} ready on :{a.port}", flush=True)
n = 0
while True:
    msg = sock.recv()
    t_recv = time.time()
    if msg == b"PING":
        sock.send(b"PONG:" + a.arm.encode()); continue
    if msg == b"STOP":
        sock.send(b"BYE"); break
    try:  # a malformed request gets an ERR reply (the client aborts) instead of killing the server
        z = np.load(io.BytesIO(msg), allow_pickle=False)
        req_arm = str(z["arm"]) if "arm" in z.files else None
        if req_arm != a.arm:  # refuse to serve a client of another arm (or an old client without a label)
            sock.send(f"ERR arm mismatch: server={a.arm} request={req_arm}".encode())
            print(f"[server] REFUSED request labelled {req_arm}", flush=True); continue
        req_suite = str(z["suite"]) if "suite" in z.files else None
        t0 = time.perf_counter()
        pix = torch.from_numpy(z["pixels_u8"]).permute(0, 3, 1, 2).float().div_(255.0)  # same as LeRobot: uint8 -> float32 / 255
        timing = {}
        x = infer(pix, torch.from_numpy(z["lang_tokens"]), torch.from_numpy(z["lang_mask"]), torch.from_numpy(z["state"]),
                  torch.from_numpy(z["noise"]), timing)
        out = x.detach().float().cpu().numpy()
        server_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        sock.send(f"ERR server exception: {type(e).__name__}: {e}".encode()[:500])
        print(f"[server] ERROR {type(e).__name__}: {e}", flush=True); continue
    buf = io.BytesIO()
    np.savez(buf, chunk=out, server_ms=np.float64(server_ms), **{k: np.float64(v) for k, v in timing.items()})
    sock.send(buf.getvalue())
    n += 1
    tag = z["tag"].tolist() if "tag" in z.files else [-1, -1, -1]
    logf.write(json.dumps({"n": n, "arm": a.arm, "suite": req_suite, "t_recv": t_recv, "t_send": time.time(),
                           "rollout": tag[0], "env": tag[1], "chunk": tag[2],
                           "server_ms": server_ms, **timing}) + "\n"); logf.flush()
print("[server] stopped", flush=True)
