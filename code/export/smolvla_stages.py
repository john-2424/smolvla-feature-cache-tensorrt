# SPDX-License-Identifier: Apache-2.0
# Portions of this file are adapted from LeRobot (https://github.com/huggingface/lerobot),
# commit e5be0c16be1df4ae004abb4167842a7456c4cd54, Copyright 2025 The HuggingFace Inc. team,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified for this project: the functions named in THIRD_PARTY.md section 1 were rewritten
# (explicit K/V tensors instead of DynamicCache, cat-based RoPE, host-side time embedding / cache reads).
# The rest of the file is original work under the same licence. See NOTICE.
"""v3 · SmolVLA split into three export-friendly stages (our own exporter, LeRobot 0.7.1 @ e5be0c1).

Why three stages: SmolVLA's inference is (1) a frozen vision encoder per camera, (2) one pass of the
frozen 16-layer language model over [image tokens, language tokens, state token] that fills a
key/value cache, and (3) ten Euler steps of the action expert that read that cache. Each stage has
static shapes, so each becomes one ONNX graph and one TensorRT engine; the Euler loop stays in the
runtime (host), exactly as in LeRobot (`euler_integrate`).

How: the stages re-use the policy's own modules and weights, but replace LeRobot's mutable
`DynamicCache` with explicit K/V tensors, RoPE's in-place slice writes with `torch.cat`, and the
float64 time embedding with an input computed on the host (bit-identical to LeRobot's float64
computation cast to the model dtype). `tests/` compare these stages against
`VLAFlowMatching.sample_actions` with the same noise.

Shapes (batch 1, 2 cameras, 48 language tokens padded to max_length):
  vision:      pixels (2,3,256,256) f32 in [0,1]            -> img_emb (2,64,960)
  prefix:      img_emb (2,64,960), lang_tokens (1,48) i64, lang_mask (1,48) bool, state (1,32) f32
               -> K (16,1,Lp,5,64), V (16,1,Lp,5,64), prefix_pad (1,Lp) bool, with Lp = 2*64+48+1 = 177
  expert_step: x_t (1,50,32) f32, time_emb (1,720), K, V, prefix_pad -> v_t (1,50,32) f32
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks, resize_with_pad


def rope_cat(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0) -> torch.Tensor:
    """apply_rope from smolvlm_with_expert.py, written with cat instead of in-place slice writes."""
    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x = x.to(torch.float32)
    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x[..., :d_half], x[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def eager_attention(mask, q, k, v, n_heads, n_kv, head_dim, big_neg=None):
    """eager_attention_forward from smolvlm_with_expert.py (fp32 scores, GQA by repeat)."""
    b, s_k = k.shape[0], k.shape[1]
    g = n_heads // n_kv
    k = k[:, :, :, None, :].expand(b, s_k, n_kv, g, head_dim).reshape(b, s_k, n_kv * g, head_dim)
    v = v[:, :, :, None, :].expand(b, s_k, n_kv, g, head_dim).reshape(b, s_k, n_kv * g, head_dim)
    q = q.to(torch.float32).transpose(1, 2)
    k = k.to(torch.float32).transpose(1, 2)
    w = torch.matmul(q, k.transpose(2, 3)) * (head_dim**-0.5)
    w = w.to(torch.float32)
    neg = torch.finfo(w.dtype).min if big_neg is None else big_neg
    w = torch.where(mask[:, None, :, :], w, torch.tensor(neg, dtype=w.dtype, device=w.device))
    p = torch.softmax(w, dim=-1).to(v.dtype)
    o = torch.matmul(p, v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    return o.reshape(b, -1, n_kv * g * head_dim)


class _Base(nn.Module):
    """Holds config numbers only; each stage registers just the sub-modules it uses (slim exports)."""

    def __init__(self, policy):
        super().__init__()
        self.cfg = policy.config
        vwe = policy.model.vlm_with_expert
        tc = vwe.config.text_config
        self.n_heads, self.n_kv, self.head_dim = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.n_layers = vwe.num_vlm_layers
        self.every = vwe.self_attn_every_n_layers
        self.cross = "cross" in vwe.attention_mode
        if self.cfg.add_image_special_tokens or self.cfg.prefix_length > 0:
            raise NotImplementedError("special image tokens / fixed prefix_length not used by the LIBERO checkpoints")

    def is_self_attn_layer(self, i):
        return (not self.cross) or (self.every > 0 and i % self.every == 0)


class VisionStage(_Base):
    """prepare_images (resize-with-pad to 512, [0,1]->[-1,1]) + embed_image + sqrt(dim) scaling."""

    def __init__(self, policy):
        super().__init__(policy)
        vm = policy.model.vlm_with_expert.get_vlm_model()
        self.vision_model, self.connector = vm.vision_model, vm.connector

    def forward(self, pixels):  # (N,3,256,256) float32 in [0,1]
        w, h = self.cfg.resize_imgs_with_padding  # stored as (width, height)
        img = resize_with_pad(pixels, h, w, pad_value=0)
        img = img * 2.0 - 1.0
        dt = next(self.vision_model.parameters()).dtype
        emb = self.connector(self.vision_model(pixel_values=img.to(dt), patch_attention_mask=None).last_hidden_state)
        return emb * torch.tensor(emb.shape[-1] ** 0.5, dtype=emb.dtype, device=emb.device)


class PrefixStage(_Base):
    """embed_prefix (images already embedded) + the frozen LM pass that fills the K/V cache."""

    def __init__(self, policy):
        super().__init__(policy)
        vwe = policy.model.vlm_with_expert
        tm = vwe.get_vlm_model().text_model
        self.embed_tokens, self.state_proj = tm.get_input_embeddings(), policy.model.state_proj
        self.vlm_layers = nn.ModuleList(list(tm.layers)[: self.n_layers])

    def forward(self, img_emb, lang_tokens, lang_mask, state):
        b = state.shape[0]
        n_cam, n_img = img_emb.shape[0] // b, img_emb.shape[1]
        embs, pads, att = [], [], []
        for c in range(n_cam):
            e = img_emb[c * b:(c + 1) * b]
            embs.append(e)
            pads.append(torch.ones(b, n_img, dtype=torch.bool, device=e.device))
            att += [0] * n_img
        lang = self.embed_tokens(lang_tokens)
        lang = lang * math.sqrt(lang.shape[-1])
        embs.append(lang); pads.append(lang_mask.bool()); att += [0] * lang.shape[1]
        st = self.state_proj(state.to(self.state_proj.weight.dtype))[:, None, :].to(lang.dtype)
        embs.append(st); pads.append(torch.ones(b, 1, dtype=torch.bool, device=st.device)); att += [1]
        x = torch.cat(embs, dim=1)
        pad = torch.cat(pads, dim=1)
        att = torch.tensor(att, dtype=torch.bool, device=pad.device)[None, :].expand(b, -1)
        mask2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        ks, vs = [], []
        for i in range(self.n_layers):
            L = self.vlm_layers[i]
            h = L.input_layernorm(x).to(dtype=L.self_attn.q_proj.weight.dtype)
            shp = (*h.shape[:-1], -1, L.self_attn.head_dim)
            q = rope_cat(L.self_attn.q_proj(h).view(shp), pos)
            k = rope_cat(L.self_attn.k_proj(h).view(shp), pos)
            v = L.self_attn.v_proj(h).view(shp)
            ks.append(k); vs.append(v)
            if i == self.n_layers - 1:
                break  # the last layer's output is never read by the expert (only its K/V are)
            a = eager_attention(mask2d, q, k, v, self.n_heads, self.n_kv, self.head_dim)
            a = a.to(L.self_attn.o_proj.weight.dtype)
            y = L.self_attn.o_proj(a) + x
            x = L.mlp(L.post_attention_layernorm(y)) + y
        return torch.stack(ks, 0), torch.stack(vs, 0), pad


class ExpertStepStage(_Base):
    """One denoise_step: embed_suffix + expert layers reading the prefix K/V + action_out_proj."""

    def __init__(self, policy):
        super().__init__(policy)
        m, vwe = policy.model, policy.model.vlm_with_expert
        _, el = vwe.get_model_layers([vwe.get_vlm_model().text_model, vwe.lm_expert])
        assert all(e is not None for e in el), "expert layer skipping (num_expert_layers > 0) not supported here"
        self.expert_layers = nn.ModuleList(el)
        self.expert_norm = vwe.lm_expert.norm
        self.action_in_proj, self.action_out_proj = m.action_in_proj, m.action_out_proj
        self.action_time_mlp_in, self.action_time_mlp_out = m.action_time_mlp_in, m.action_time_mlp_out

    def forward(self, x_t, time_emb, K, V, prefix_pad):
        m = self
        a = m.action_in_proj(x_t.to(m.action_in_proj.weight.dtype))
        te = time_emb.to(a.dtype)[:, None, :].expand_as(a)
        h = m.action_time_mlp_out(F.silu(m.action_time_mlp_in(torch.cat([a, te], dim=2))))
        h = h.to(self.expert_layers[0].input_layernorm.weight.dtype)
        b, s = h.shape[0], h.shape[1]
        lp = prefix_pad.shape[1]
        suf_pad = torch.ones(b, s, dtype=torch.bool, device=h.device)
        suf_att = torch.ones(b, s, dtype=torch.bool, device=h.device)
        full = torch.cat([prefix_pad[:, None, :].expand(b, s, lp), make_att_2d_masks(suf_pad, suf_att)], dim=2)
        pos = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suf_pad, dim=1) - 1
        for i in range(self.n_layers):
            E = self.expert_layers[i]
            if E is None:
                continue
            hn = E.input_layernorm(h).to(dtype=E.self_attn.q_proj.weight.dtype)
            shp = (*hn.shape[:-1], -1, E.self_attn.head_dim)
            if self.is_self_attn_layer(i):
                q = rope_cat(E.self_attn.q_proj(hn).view(shp), pos)
                k = rope_cat(E.self_attn.k_proj(hn).view(shp), pos)
                v = E.self_attn.v_proj(hn).view(shp)
                k = torch.cat([K[i].to(k.dtype), k], dim=1)
                v = torch.cat([V[i].to(v.dtype), v], dim=1)
                att = eager_attention(full, q, k, v, self.n_heads, self.n_kv, self.head_dim)
            else:
                kk = K[i].to(E.self_attn.k_proj.weight.dtype).reshape(b, lp, -1)
                vv = V[i].to(E.self_attn.v_proj.weight.dtype).reshape(b, lp, -1)
                k = E.self_attn.k_proj(kk).view(b, lp, -1, E.self_attn.head_dim)
                v = E.self_attn.v_proj(vv).view(b, lp, -1, E.self_attn.head_dim)
                epos = pos - torch.min(pos, dim=1, keepdim=True).values
                q = rope_cat(E.self_attn.q_proj(hn).view(shp), epos)
                att = eager_attention(full[:, :, :lp], q, k, v, self.n_heads, self.n_kv, self.head_dim)
            att = att.to(E.self_attn.o_proj.weight.dtype)
            y = E.self_attn.o_proj(att) + h
            h = E.mlp(E.post_attention_layernorm(y)) + y
        h = self.expert_norm(h)[:, -self.cfg.chunk_size:].to(torch.float32)
        return m.action_out_proj(h.to(m.action_out_proj.weight.dtype)).to(torch.float32)


def time_embedding(policy, t: float, batch: int = 1, device="cpu", dtype=torch.float32):
    """Host-side time embedding, identical to embed_suffix (float64 sin/cos, cast to the action dtype)."""
    tt = torch.full((batch,), t, dtype=torch.float32, device=device)
    e = create_sinusoidal_pos_embedding(tt, policy.model.vlm_with_expert.expert_hidden_size,
                                        policy.config.min_period, policy.config.max_period, device=torch.device(device))
    return e.to(dtype)


def euler_times(num_steps: int):
    dt = -1.0 / num_steps
    return [1.0 + s * dt for s in range(num_steps)], dt


@torch.no_grad()
def run_stages(policy, vision, prefix, expert, pixels, lang_tokens, lang_mask, state, noise, record=None):
    """The deployment runtime in PyTorch: vision -> prefix -> 10 x expert_step with the Euler update."""
    img_emb = vision(pixels)
    K, V, pad = prefix(img_emb, lang_tokens, lang_mask, state)
    times, dt = euler_times(policy.config.num_steps)
    x = noise
    act_dtype = policy.model.action_in_proj.weight.dtype
    for k, t in enumerate(times):
        te = time_embedding(policy, t, x.shape[0], x.device, act_dtype)
        v = expert(x, te, K, V, pad)
        if record is not None:
            record.append({"step": k, "t": t, "x_t": x.clone(), "time_emb": te.clone(), "v_t": v.clone()})
        x = x + dt * v
    return x, {"img_emb": img_emb, "K": K, "V": V, "prefix_pad": pad}


class FP32Island(nn.Module):
    """Run a sub-module in float32 and cast the result back to the input dtype."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x.float()).to(x.dtype)


def apply_precision(policy, precision: str):
    """fp32: everything float32 (strict reference).
    fp16: everything float16 except the built-in FP32 islands (RMSNorm variance, attention scores and
          softmax are computed in float32 by the model code / our stages).
    fp16i: fp16 + extra FP32 islands: the small action/time/state projections, and the vision MLP
          activation (tanh-GELU's x^3 term overflows float16 for |x| > 40.3) computed in float32."""
    if precision == "native":  # LeRobot's own dtype layout (bf16 VLM/expert weights, fp32 small projections)
        return policy
    policy = policy.float()
    if precision == "fp32":
        return policy
    policy = policy.half()
    if precision == "fp16i":
        m = policy.model
        for mod in (m.action_in_proj, m.action_out_proj, m.action_time_mlp_in, m.action_time_mlp_out, m.state_proj):
            mod.float()
        vm = m.vlm_with_expert.get_vlm_model().vision_model
        for layer in vm.encoder.layers:
            layer.mlp.activation_fn = FP32Island(layer.mlp.activation_fn)
    elif precision != "fp16":
        raise ValueError(precision)
    return policy
