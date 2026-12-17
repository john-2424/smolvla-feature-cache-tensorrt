"""v3 · Closed loop with the policy served from the Orin NX: LeRobot's own `lerobot-eval`, unchanged,
except that SmolVLA's action-chunk computation is a request to the NX server.

Everything else is LeRobot: LIBERO env, fixed init states, observation processing, the policy's
preprocessor (rename, tokenizer, state normalisation), the n_action_steps queue in select_action and
the postprocessor (action un-normalisation). The local policy object is loaded on the CPU only to
reuse prepare_state and the config; its weights are never used for actions.

Noise pairing: every chunk's noise is drawn from a generator seeded by (rollout index, env index in the
batch, chunk index within the episode), so all arms see identical noise for the same episode and
chunk position.

Environment: V3_SERVER=tcp://<nx-address>:5555  V3_REQ_LOG=<jsonl path>  V3_ARM=<label>
"""
import hashlib, io, json, os, sys, time

import numpy as np
import torch
import zmq

import lerobot.scripts.lerobot_eval as E
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

SERVER = os.environ["V3_SERVER"]
ARM = os.environ["V3_ARM"]  # required: the server refuses requests whose label differs from its own arm
SUITE = os.environ.get("V3_SUITE", "")
LOG = open(os.environ.get("V3_REQ_LOG", os.path.expanduser(f"~/msd_v3/logs/remote_{ARM}.jsonl")), "a")
_orig_make_policy = E.make_policy
L = 48


def _seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little") & ((1 << 63) - 1)


def make_remote_policy(*args, **kwargs):
    policy = _orig_make_policy(*args, **kwargs)
    zctx = zmq.Context.instance()
    sock = zctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 120_000)  # a chunk takes <= ~1.3 s; a dead server makes the block fail, not hang
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(SERVER)
    sock.send(b"PING")
    pong = sock.recv()
    if pong != b"PONG:" + ARM.encode():
        raise SystemExit(f"[remote_eval] server answered {pong!r}, expected arm {ARM}: refusing to run (mislabel guard)")
    st = {"rollout": -1, "chunk": None}
    orig_reset = policy.reset

    def reset():
        orig_reset()
        st["rollout"] += 1
        st["chunk"] = None

    def get_action_chunk(batch, noise=None, **kw):
        cams = [batch["observation.images.camera1"], batch["observation.images.camera2"]]
        state = policy.prepare_state(batch).float()
        lt, lm = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
        if lt.shape[1] < L:
            pad_id = policy.model.vlm_with_expert.processor.tokenizer.pad_token_id
            lt = torch.cat([lt, torch.full((lt.shape[0], L - lt.shape[1]), pad_id, dtype=lt.dtype, device=lt.device)], 1)
            lm = torch.cat([lm, torch.zeros((lm.shape[0], L - lm.shape[1]), dtype=torch.bool, device=lm.device)], 1)
        assert lt.shape[1] == L, f"language width {lt.shape[1]} != {L}"
        B = state.shape[0]
        if st["chunk"] is None:
            st["chunk"] = [0] * B
        outs = []
        for i in range(B):
            u8 = [(c[i].clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy() for c in cams]
            g = torch.Generator().manual_seed(_seed(st["rollout"], i, st["chunk"][i]))
            nz = torch.randn(1, policy.config.chunk_size, policy.config.max_action_dim, generator=g)
            buf = io.BytesIO()
            np.savez(buf, pixels_u8=np.stack(u8, 0), lang_tokens=lt[i:i + 1].cpu().numpy().astype(np.int64),
                     lang_mask=lm[i:i + 1].cpu().numpy(), state=state[i:i + 1].cpu().numpy().astype(np.float32),
                     noise=nz.numpy().astype(np.float32),
                     tag=np.array([st["rollout"], i, st["chunk"][i]], dtype=np.int64),  # logged by the server (NX clock)
                     arm=np.array(ARM), suite=np.array(SUITE))
            t0 = time.perf_counter()
            sock.send(buf.getvalue())
            rep = sock.recv()
            if rep.startswith(b"ERR"):
                raise SystemExit(f"[remote_eval] server refused: {rep.decode()}")
            z = np.load(io.BytesIO(rep), allow_pickle=False)
            rtt = (time.perf_counter() - t0) * 1000
            outs.append(torch.from_numpy(z["chunk"]))
            LOG.write(json.dumps({"arm": ARM, "t": time.time(), "rollout": st["rollout"], "env": i, "chunk": st["chunk"][i],
                                  "rtt_ms": rtt, "server_ms": float(z["server_ms"]), "chunk_ms": float(z["chunk_ms"]),
                                  "vision_ms": float(z["vision_ms"]), "prefix_ms": float(z["prefix_ms"]),
                                  "expert10_ms": float(z["expert10_ms"])}) + "\n")
            st["chunk"][i] += 1
        LOG.flush()
        actions = torch.cat(outs, 0)[:, :, : policy.config.action_feature.shape[0]]
        return actions.to(state.device)

    policy.reset = reset
    policy._get_action_chunk = get_action_chunk
    return policy


E.make_policy = make_remote_policy

if __name__ == "__main__":
    E.main()
