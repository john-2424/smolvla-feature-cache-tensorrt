"""v3 · CPU-only tests for the whole-fp32 evaluation of config 7 (fp32_reload.py + eval_fp32_expert.py V3_EVAL_ALL_FP32=1).
No GPU, no download. Usage:  CUDA_VISIBLE_DEVICES="" python -I test_fp32_reload.py   (exit 0 = all passed)
  A  reload logic (tiny module with a tied weight, a conv, a persistent fp32 buffer, a non-persistent buffer and an int
     buffer), saved with safetensors.save_model when safetensors is installed (else the same dict with the tied
     duplicate dropped by hand): the LeRobot-style bf16 load is NOT bit-exact; after .float() + reload_and_check every
     tensor is bit-exact and float32 and the forward equals the fp32 reference bit for bit; unexpected / missing /
     bf16-in-file / shape errors are caught; bits_equal tells -0.0 from +0.0.
  B  forward probe: fp32 passes; a bf16 input, CPU bf16 autocast and a required module that never ran all fail;
     only the policy's input features decide the batch check (an unused float64 key does not fail; no overlap = all keys).
  C  wrapper composition with a FAKE lerobot package (subprocess): V3_EVAL_ALL_FP32=1 V3_EGL_INDEX=0 runs a stand-in
     egl_pinned_eval.py that re-executes lerobot.scripts.lerobot_eval with runpy (as the real one does); the fresh
     module must get the fp32 wrapper, the report must say all_ok, the policy run must be fp32. Default mode
     (no V3_EVAL_ALL_FP32) must keep the old make_policy_fp32 and call E.main(). Fixer 2026-11-30: the run id lands in
     the report, a batch passed as a keyword works, a stale report is deleted at import.
  D  (skipped unless the real lerobot imports) lerobot_eval exports make_policy from the factory; reports where
     LeRobot's eval / SmolVLA source mention autocast / bfloat16.
"""
import json, os, shutil, subprocess, sys, tempfile, textwrap, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import torch
import torch.nn as nn

import fp32_reload as R

try:
    from safetensors.torch import save_model, load_file
    HAVE_ST = True
except ImportError:
    HAVE_ST = False


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.vision = nn.Conv2d(3, 8, 2, stride=2)
        self.lin = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 16, bias=False)
        self.head.weight = self.embed.weight  # tied (safetensors.save_model keeps one name)
        self.register_buffer("scale", torch.randn(8))
        self.register_buffer("tmp", torch.randn(8), persistent=False)
        self.register_buffer("steps", torch.tensor([3, 5], dtype=torch.long))

    def forward(self, tok, img):
        v = self.vision(img).mean(dim=(2, 3))
        h = self.embed(tok).mean(1) + v
        h = self.norm(self.lin(h) * self.scale)
        return self.head(h)


def read_json(p):
    with open(p) as f:
        return json.load(f)


def ref_and_file(tmp):
    torch.manual_seed(0)
    ref = Tiny()
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(torch.randn_like(p) * 0.37 + 0.011)  # generic fp32 values (not bf16-representable)
        ref.scale.copy_(torch.randn(8) * 1.3)
    if HAVE_ST:
        path = os.path.join(tmp, "model.safetensors")
        save_model(ref, path)
        sd = load_file(path)
    else:
        sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
        sd.pop("head.weight")  # what save_model drops for the tied pair
    return ref, sd


def lerobot_style_load(sd):
    """Build in bf16 and copy the fp32 file into it (rounds), as LeRobot does for SmolVLA's VLM + expert."""
    torch.manual_seed(1)
    m = Tiny().to(torch.bfloat16)
    m.load_state_dict(sd, strict=False)
    return m


class A_Reload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.ref, self.sd = ref_and_file(self.tmp)
        torch.manual_seed(2)
        self.tok = torch.randint(0, 16, (4, 5))
        self.img = torch.randn(4, 3, 8, 8)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_file_has_tied_key_dropped(self):
        self.assertIn("embed.weight", self.sd)
        self.assertNotIn("head.weight", self.sd)
        self.assertNotIn("tmp", self.sd)  # non-persistent buffer never saved
        self.assertTrue(all(t.dtype == torch.float32 for t in self.sd.values() if t.is_floating_point()))

    def test_bf16_load_is_not_exact_and_is_rejected(self):
        m = lerobot_style_load(self.sd)
        rep = R.reload_and_check(m, self.sd)  # not cast first: the check must refuse
        self.assertFalse(rep["ok"])
        self.assertGreater(rep["params_non_fp32"], 0)
        self.assertGreater(rep["checked_not_fp32"], 0)
        m.float()  # cast WITHOUT reloading: values are bf16-rounded, so they differ from the file
        self.assertTrue(any(not R.bits_equal(m.state_dict()[k], t) for k, t in self.sd.items() if t.is_floating_point()))

    def test_cast_then_reload_is_bit_exact(self):
        m = lerobot_style_load(self.sd)
        m.float()
        rep = R.reload_and_check(m, self.sd)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["bit_mismatches"], 0)
        self.assertEqual(rep["tied_aliases"], 1)
        self.assertEqual(rep["tied_alias_examples"], {"head.weight": "embed.weight"})
        self.assertEqual(rep["tensors_checked"], len(self.sd) + 1)
        self.assertEqual(rep["persistent_buffers_in_file"], 2)  # scale (float) + steps (long)
        self.assertEqual(rep["param_numel"], sum(p.numel() for p in self.ref.parameters()))
        self.assertIs(m.head.weight, m.embed.weight)  # the tie survives .float()
        for (n, p), (n2, q) in zip(m.named_parameters(), self.ref.named_parameters()):
            self.assertEqual(n, n2); self.assertEqual(p.dtype, torch.float32); self.assertTrue(R.bits_equal(p, q), n)
        self.assertEqual(m.steps.dtype, torch.long)
        with torch.no_grad():
            self.assertTrue(R.bits_equal(m(self.tok, self.img), self.ref(self.tok, self.img)))

    def test_unexpected_key(self):
        m = lerobot_style_load(self.sd).float()
        sd = dict(self.sd); sd["extra.weight"] = torch.zeros(2)
        rep = R.reload_and_check(m, sd)
        self.assertFalse(rep["ok"]); self.assertFalse(rep["loaded"]); self.assertEqual(rep["unexpected_keys"], 1)

    def test_missing_key(self):
        m = lerobot_style_load(self.sd).float()
        sd = dict(self.sd); sd.pop("lin.bias")
        rep = R.reload_and_check(m, sd)
        self.assertFalse(rep["ok"]); self.assertFalse(rep["loaded"]); self.assertEqual(rep["missing_examples"], ["lin.bias"])

    def test_untied_missing_alias_is_missing(self):
        m = lerobot_style_load(self.sd).float()
        m.head.weight = nn.Parameter(m.embed.weight.detach().clone())  # break the tie: head.weight must now be in the file
        rep = R.reload_and_check(m, self.sd)
        self.assertFalse(rep["ok"]); self.assertEqual(rep["missing_examples"], ["head.weight"])

    def test_bf16_tensor_in_file(self):
        m = lerobot_style_load(self.sd).float()
        sd = dict(self.sd); sd["lin.weight"] = sd["lin.weight"].to(torch.bfloat16)
        rep = R.reload_and_check(m, sd)
        self.assertFalse(rep["ok"]); self.assertEqual(rep["file_non_fp32_float_tensors"], 1)

    def test_shape_mismatch_raises(self):
        m = lerobot_style_load(self.sd).float()
        sd = dict(self.sd); sd["lin.bias"] = torch.zeros(9)
        with self.assertRaises(RuntimeError):
            R.reload_and_check(m, sd)

    def test_bits_equal(self):
        z, nz = torch.tensor([0.0]), torch.tensor([-0.0])
        self.assertTrue(torch.equal(z, nz))
        self.assertFalse(R.bits_equal(z, nz))
        nan = torch.tensor([float("nan")])
        self.assertTrue(R.bits_equal(nan, nan.clone()))
        self.assertFalse(R.bits_equal(z, z.double()))
        self.assertFalse(R.bits_equal(torch.tensor([1.0]), torch.tensor([1.0 + 2 ** -23])))


class B_ForwardProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        self.ref, sd = ref_and_file(tmp)
        self.m = lerobot_style_load(sd).float()
        R.reload_and_check(self.m, sd)
        self.tok = torch.randint(0, 16, (2, 3))
        self.img = torch.randn(2, 3, 8, 8)

    def test_fp32_passes(self):
        st = {}
        R.install_forward_probe(self.m, st)
        self.assertEqual(st["hooked"], 5)  # embed, vision, lin, norm, head (the tied head owns the same weight)
        with torch.no_grad():
            self.m(self.tok, self.img)
        rep = R.forward_probe_report(st, ("vision", "lin", "head"))
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["fired"], 5)
        self.assertFalse(any(m._forward_hooks for m in self.m.modules()))  # all hooks removed after the first call

    def test_bf16_input_fails(self):
        """A module that silently upcasts a bf16 input (as SmolVLA's .to(weight.dtype) sites would) is still caught.
        (A plain fp32 Linear/Conv given a bf16 input raises in PyTorch itself, before any hook.)"""
        class Caster(nn.Module):
            def __init__(self):
                super().__init__(); self.w = nn.Parameter(torch.ones(4))
            def forward(self, x):
                return x.float() * self.w
        c, st = Caster(), {}
        R.install_forward_probe(c, st)
        with self.assertRaises(AssertionError):
            with torch.no_grad():
                c(torch.ones(4, dtype=torch.bfloat16))
        self.assertIn("input torch.bfloat16", json.dumps(st["violations"]))
        self.assertFalse(R.forward_probe_report(st)["ok"])

    def test_autocast_fails(self):
        st = {}
        R.install_forward_probe(self.m, st)
        with self.assertRaises(AssertionError):
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                self.m(self.tok, self.img)
        self.assertIn("autocast enabled (cpu)", json.dumps(st["violations"]))

    def test_required_not_fired(self):
        st = {}
        R.install_forward_probe(self.m, st)
        with torch.no_grad():
            self.m.lin(torch.randn(2, 8))
        rep = R.forward_probe_report(st, ("lin", "vision"))
        self.assertFalse(rep["ok"]); self.assertEqual(rep["required_not_fired"], ["vision"])

    def test_batch_report(self):
        self.assertTrue(R.batch_dtype_report({"a": torch.zeros(2), "t": ["x"], "i": torch.zeros(2, dtype=torch.long)})["ok"])
        self.assertFalse(R.batch_dtype_report({"a": torch.zeros(2, dtype=torch.bfloat16)})["ok"])

    def test_batch_report_only_input_features_decide(self):
        b = {"observation.state": torch.zeros(2), "observation.images.camera1": torch.zeros(1, 3, 2, 2),
             "observation.extra": torch.zeros(2, dtype=torch.float64)}
        feats = ["observation.state", "observation.images.camera1", "observation.images.camera3"]
        r = R.batch_dtype_report(b, feats)
        self.assertTrue(r["ok"], r); self.assertTrue(r["keys_from_input_features"])
        self.assertEqual(r["ignored_non_fp32"], ["observation.extra"])
        self.assertEqual(r["checked_keys"], ["observation.images.camera1", "observation.state"])
        b["observation.state"] = b["observation.state"].to(torch.bfloat16)  # a USED key in bf16 still fails
        self.assertFalse(R.batch_dtype_report(b, feats)["ok"])
        # no overlap with the features (e.g. a rename mismatch): every floating key decides, never a vacuous pass
        r = R.batch_dtype_report({"x": torch.zeros(2, dtype=torch.float64)}, feats)
        self.assertFalse(r["ok"]); self.assertFalse(r["keys_from_input_features"])

    def test_precision_context(self):
        c = R.precision_context(self.m)
        self.assertIn("tf32_matmul", c); self.assertIn("meaning", c); self.assertEqual(c["attn_implementation"], {})


FAKE_FACTORY = '''
import types
import torch, torch.nn as nn
class P(nn.Module):
    config = types.SimpleNamespace(input_features={"observation.state": None, "observation.images.camera1": None})
    def __init__(self):
        super().__init__()
        self.vision_model = nn.Linear(4, 4); self.text_model = nn.Linear(4, 4)
        self.lm_expert = nn.Linear(4, 4); self.action_out_proj = nn.Linear(4, 2)
    def select_action(self, batch):
        x = batch["observation.state"]
        return self.action_out_proj(self.lm_expert(self.text_model(self.vision_model(x))))
def make_policy(cfg=None, **kw):
    torch.manual_seed(0)
    p = P().to(torch.bfloat16)  # LeRobot-style: built in bf16, fp32 file copied in (rounded)
    from safetensors_stub import load
    p.load_state_dict(load(cfg.pretrained_path), strict=False)
    return p
'''
FAKE_EVAL = '''
import json, os, sys, types
import torch
from lerobot.policies.factory import make_policy
def main():
    cfg = types.SimpleNamespace(pretrained_path=os.environ["T_CKPT"], use_amp=False)
    pol = make_policy(cfg=cfg, env_cfg=None)
    b = {"observation.state": torch.ones(1, 4), "task": ["x"], "observation.unused": torch.ones(1, dtype=torch.float64)}
    out = pol.select_action(batch=b) if os.environ.get("T_KW") else pol.select_action(b)
    pol.select_action({"observation.state": torch.ones(1, 4)})
    json.dump({"out_dtype": str(out.dtype), "main_module": __name__,
               "wrapper": getattr(make_policy, "__qualname__", "")}, open(os.environ["T_OUT"], "w"))
if __name__ == "__main__":
    main()
'''
FAKE_EGL = '''
import runpy, sys
print("[fake egl_pinned_eval] pinned", flush=True)
sys.argv = ["lerobot_eval"] + sys.argv[1:]
runpy.run_module("lerobot.scripts.lerobot_eval", run_name="__main__", alter_sys=True)
'''
STUB = '''
import os, torch
def load(d):
    return torch.load(os.path.join(d, "sd.pt"))
'''


class C_WrapperComposition(unittest.TestCase):
    """The real eval_fp32_expert.py + fp32_reload.py next to a fake lerobot package and a stand-in egl_pinned_eval.py."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        for f in ("eval_fp32_expert.py", "fp32_reload.py"):
            shutil.copy(os.path.join(HERE, f), self.d)
        os.makedirs(os.path.join(self.d, "lerobot", "policies")); os.makedirs(os.path.join(self.d, "lerobot", "scripts"))
        for rel, txt in (("lerobot/__init__.py", ""), ("lerobot/policies/__init__.py", ""), ("lerobot/scripts/__init__.py", ""),
                         ("lerobot/policies/factory.py", FAKE_FACTORY), ("lerobot/scripts/lerobot_eval.py", FAKE_EVAL),
                         ("egl_pinned_eval.py", FAKE_EGL), ("safetensors_stub.py", STUB)):
            with open(os.path.join(self.d, rel), "w") as f:
                f.write(textwrap.dedent(txt))
        # the "checkpoint": generic fp32 values (model.safetensors, or sd.pt via a stub when safetensors is missing)
        self.ck = os.path.join(self.d, "ckpt"); os.makedirs(self.ck)
        sys.path.insert(0, self.d)
        try:
            torch.manual_seed(5)
            import importlib
            fac = importlib.import_module("lerobot.policies.factory")
            sd = {k: torch.randn_like(v, dtype=torch.float32) * 0.3 for k, v in fac.P().state_dict().items()}
        finally:
            sys.path.remove(self.d)
            for k in [k for k in sys.modules if k == "lerobot" or k.startswith("lerobot.")]:
                del sys.modules[k]
        torch.save(sd, os.path.join(self.ck, "sd.pt"))
        if HAVE_ST:
            from safetensors.torch import save_file
            save_file(sd, os.path.join(self.ck, "model.safetensors"))
        else:  # no safetensors here: a stub package whose load_file reads the same tensors from sd.pt
            os.makedirs(os.path.join(self.d, "safetensors"))
            open(os.path.join(self.d, "safetensors", "__init__.py"), "w").close()
            with open(os.path.join(self.d, "safetensors", "torch.py"), "w") as f:
                f.write("import os, torch\n\ndef load_file(path):\n"
                        "    return torch.load(os.path.join(os.path.dirname(path), 'sd.pt'))\n")
        self.sd = sd

    def run_wrapper(self, extra_env):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("V3_", "PYTHON"))}
        env.update({"PYTHONPATH": self.d, "T_CKPT": self.ck, "T_OUT": os.path.join(self.d, "out.json"),
                    "CUDA_VISIBLE_DEVICES": ""}, **extra_env)
        return subprocess.run([sys.executable, os.path.join(self.d, "eval_fp32_expert.py"), "--policy.path=x"],
                              env=env, capture_output=True, text=True, timeout=300)

    def test_all_fp32_via_egl_route(self):
        rep_p = os.path.join(self.d, "rep.json")
        r = self.run_wrapper({"V3_EVAL_ALL_FP32": "1", "V3_EGL_INDEX": "0", "V3_FP32_REPORT": rep_p, "V3_RUN_ID": "rid-1",
                              "V3_EXPECT_PARAM_NUMEL": str(sum(v.numel() for v in self.sd.values()))})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("make_policy wrapper installed in", r.stdout)
        self.assertIn("[fake egl_pinned_eval] pinned", r.stdout)
        out = read_json(os.path.join(self.d, "out.json"))
        self.assertEqual(out["out_dtype"], "torch.float32")
        self.assertEqual(out["main_module"], "__main__")
        rep = read_json(rep_p)
        self.assertTrue(rep["all_ok"], rep)
        self.assertTrue(rep["load"]["ok"]); self.assertEqual(rep["load"]["bit_mismatches"], 0)
        self.assertEqual(rep["load"]["dtype_numel_before_cast"], {"bfloat16": rep["load"]["param_numel"]})
        self.assertTrue(rep["load"]["param_numel_matches_expected"])
        self.assertTrue(rep["forward_probe"]["ok"]); self.assertEqual(rep["forward_probe"]["fired"], 4)
        self.assertEqual(rep["batch"]["float_inputs"], {"observation.state": "float32", "observation.unused": "float64"})
        self.assertEqual(rep["batch"]["checked_keys"], ["observation.state"])
        self.assertEqual(rep["run_id"], "rid-1")
        self.assertIn("meaning", rep["precision"])

    def test_all_fp32_batch_as_keyword(self):
        rep_p = os.path.join(self.d, "rep.json")
        r = self.run_wrapper({"V3_EVAL_ALL_FP32": "1", "V3_EGL_INDEX": "0", "V3_FP32_REPORT": rep_p, "T_KW": "1"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(read_json(rep_p)["all_ok"])

    def test_stale_report_removed_at_import(self):
        """A report left by an earlier launch is deleted before anything runs (it must never validate this run)."""
        rep_p = os.path.join(self.d, "rep.json")
        with open(rep_p, "w") as f:
            json.dump({"all_ok": True, "run_id": "old"}, f)
        code = "import sys; sys.argv=['x']; import eval_fp32_expert as W; print('imported', W.ALL_FP32)"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("V3_", "PYTHON"))}
        env.update({"PYTHONPATH": self.d, "V3_EVAL_ALL_FP32": "1", "V3_FP32_REPORT": rep_p, "CUDA_VISIBLE_DEVICES": ""})
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300, cwd=self.d)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(os.path.exists(rep_p))

    def test_all_fp32_bad_file_fails(self):
        sd = dict(self.sd); sd["lm_expert.weight"] = sd["lm_expert.weight"].to(torch.bfloat16)
        torch.save(sd, os.path.join(self.ck, "sd.pt"))
        if HAVE_ST:
            from safetensors.torch import save_file
            save_file(sd, os.path.join(self.ck, "model.safetensors"))
        rep_p = os.path.join(self.d, "rep.json")
        r = self.run_wrapper({"V3_EVAL_ALL_FP32": "1", "V3_EGL_INDEX": "0", "V3_FP32_REPORT": rep_p})
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(read_json(rep_p)["all_ok"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "out.json")))

    def test_default_mode_unchanged(self):
        """No V3_EVAL_ALL_FP32 / V3_EGL_INDEX: the module keeps make_policy_fp32 and main() is E.main (old path)."""
        code = ("import sys; sys.path.insert(0, %r); sys.argv=['x']\n"
                "import eval_fp32_expert as W, lerobot.scripts.lerobot_eval as E\n"
                "assert E.make_policy is W.make_policy_fp32, E.make_policy\n"
                "assert not W.ALL_FP32\n"
                "print('default ok')\n") % self.d
        env = {k: v for k, v in os.environ.items() if not k.startswith(("V3_", "PYTHON"))}
        env["PYTHONPATH"] = self.d
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("default ok", r.stdout)


class D_RealLeRobot(unittest.TestCase):
    def setUp(self):
        try:
            import lerobot  # noqa: F401
            import lerobot.scripts.lerobot_eval as E
        except Exception as e:  # not installed here (e.g. the laptop): skip gracefully
            self.skipTest(f"lerobot not importable: {type(e).__name__}: {e}")
        self.E = E

    def test_make_policy_from_factory(self):
        import inspect
        mod = inspect.getmodule(self.E.make_policy)
        self.assertTrue(mod.__name__.startswith("lerobot."), mod.__name__)
        src = inspect.getsource(self.E)
        print("\n[D] lerobot_eval lines with autocast/use_amp/tf32:",
              [ln.strip() for ln in src.splitlines() if any(w in ln for w in ("autocast", "use_amp", "tf32"))])

    def test_smolvla_bf16_sites(self):
        import importlib, inspect
        for name in ("lerobot.policies.smolvla.modeling_smolvla", "lerobot.policies.smolvla.smolvlm_with_expert"):
            try:
                src = inspect.getsource(importlib.import_module(name))
            except Exception as e:
                self.skipTest(f"{name}: {e}")
            print(f"\n[D] {name} bf16/autocast/torch_dtype lines:",
                  [ln.strip() for ln in src.splitlines() if any(w in ln for w in ("bfloat16", "autocast", "torch_dtype"))])


if __name__ == "__main__":
    unittest.main(verbosity=2)
