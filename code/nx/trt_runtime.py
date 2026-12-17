"""v3 · Minimal TensorRT 10 runtime for the three SmolVLA engines, using torch CUDA tensors as I/O
buffers (no pycuda). The Euler loop runs on the host side exactly as in LeRobot's euler_integrate.
"""
import math
import time

import tensorrt as trt
import torch

_DT = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT64: torch.int64,
       trt.DataType.INT32: torch.int32, trt.DataType.BOOL: torch.bool, trt.DataType.BF16: torch.bfloat16,
       trt.DataType.INT8: torch.int8}
LOGGER = trt.Logger(trt.Logger.WARNING)


class Engine:
    def __init__(self, path, device="cuda"):
        self.path = path
        self.rt = trt.Runtime(LOGGER)
        with open(path, "rb") as f:
            self.engine = self.rt.deserialize_cuda_engine(f.read())
        assert self.engine is not None, f"failed to load {path}"
        self.ctx = self.engine.create_execution_context()
        self.device = device
        self.inputs, self.outputs = [], []
        self.out_bufs = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(n))
            dt = _DT[self.engine.get_tensor_dtype(n)]
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inputs.append((n, shape, dt))
            else:
                self.outputs.append((n, shape, dt))
                self.out_bufs[n] = torch.empty(shape, dtype=dt, device=device)
        self.stream = torch.cuda.Stream(device=device)

    def io_spec(self):
        return {"inputs": [(n, list(s), str(d)) for n, s, d in self.inputs], "outputs": [(n, list(s), str(d)) for n, s, d in self.outputs]}

    def __call__(self, feeds, sync=True):
        keep = []
        for n, shape, dt in self.inputs:
            t = feeds[n]
            t = t.to(device=self.device, dtype=dt).contiguous()
            assert tuple(t.shape) == shape, f"{n}: {tuple(t.shape)} != {shape}"
            keep.append(t)
            self.ctx.set_tensor_address(n, t.data_ptr())
        for n, _, _ in self.outputs:
            self.ctx.set_tensor_address(n, self.out_bufs[n].data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
        assert ok, "execute_async_v3 failed"
        torch.cuda.current_stream().wait_stream(self.stream)
        if sync:
            torch.cuda.synchronize()
        return {n: self.out_bufs[n] for n, _, _ in self.outputs}


def sinusoid(t, dim, min_period=4e-3, max_period=4.0, device="cuda"):
    """create_sinusoidal_pos_embedding (float64 on the host, as LeRobot does on CUDA), cast to float32."""
    tt = torch.full((1,), t, dtype=torch.float32).to(torch.float64)
    frac = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** frac
    s = tt[:, None] * (1.0 / period * 2 * math.pi)
    return torch.cat([torch.sin(s), torch.cos(s)], dim=-1).to(torch.float32).to(device)


class SmolVLARuntime:
    def __init__(self, vision, prefix, expert, num_steps=10, expert_dim=720):
        self.v, self.p, self.e = vision, prefix, expert
        self.num_steps = num_steps
        self.dt = -1.0 / num_steps
        self.times = [1.0 + s * self.dt for s in range(num_steps)]
        self.temb = [sinusoid(t, expert_dim) for t in self.times]  # precomputed once, like the host would

    @torch.no_grad()
    def chunk(self, pixels, lang_tokens, lang_mask, state, noise, timing=None):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if timing is not None else None
        if ev: ev[0].record()
        img = self.v({"pixels": pixels}, sync=False)["img_emb"]
        if ev: ev[1].record()
        o = self.p({"img_emb": img, "lang_tokens": lang_tokens, "lang_mask": lang_mask, "state": state}, sync=False)
        K, V, pad = o["K"], o["V"], o["prefix_pad"]
        if ev: ev[2].record()
        x = noise.to("cuda", torch.float32)
        for k in range(self.num_steps):
            v = self.e({"x_t": x, "time_emb": self.temb[k], "K": K, "V": V, "prefix_pad": pad}, sync=False)["v_t"]
            x = x + self.dt * v
        if ev: ev[3].record()
        torch.cuda.synchronize()
        if ev:
            timing.update(vision_ms=ev[0].elapsed_time(ev[1]), prefix_ms=ev[1].elapsed_time(ev[2]),
                          expert10_ms=ev[2].elapsed_time(ev[3]), chunk_ms=ev[0].elapsed_time(ev[3]))
        return x
