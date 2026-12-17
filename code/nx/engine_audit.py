"""v3 · Engine audit on the Orin NX: is an "INT8" engine really running INT8 GEMMs?

From trtexec's --exportLayerInfo JSON (built with --profilingVerbosity=detailed) and the build log:
  * GEMM / convolution layers (LayerType gemm, CaskGemm*, CaskConvolution, MatrixMultiply, ...) by the
    data type of their activation input and of their weight input (Int8 / Half / Float), and by tactic
    name (int8 kernels carry "i8" / "int8"); the ONNX nodes each covers (from Metadata);
  * leftover Quantize / Dequantize / Reformat layers;
  * build-log warnings: "could not find any implementation", missing scales / dynamic ranges, unfused Q/DQ;
  * plan size (MB) and sha256.
  * with --onnx_dir: every weight GEMM of the ONNX graph (MatMul/Gemm whose 2nd input is an initializer or a DQ of
    one) is located in the engine through the layer Metadata ("[ONNX Layer: name]") and counted by the precision of
    the layer that runs it (Int8 if any layer input is Int8 or the tactic is an i8 kernel; Myelin "fusion" layers
    included). This is the main number: e.g. 73/73 vision weight GEMMs in INT8 layers.
Label (fixed 2026-11-30 after review): with --onnx_dir it comes from the ONNX weight-GEMM census: "INT8" only if
weight_gemms.in_int8 > 0; "conv-only INT8" if no weight GEMM runs in INT8 but a convolution does (e.g. the naive int8n
vision patch-embed conv); else "not INT8". Without --onnx_dir the same rule uses the GEMM-like layers minus convolutions.
gemm_int8_tactics counts the GEMM-like layers (incl. Myelin "fusion" layers) with an i8 tactic; int8_input_non_i8_tactic
is a sanity counter (Int8 input but a non-i8 tactic).
Usage: python3 engine_audit.py DIR [DIR ...] [--stages vision,prefix,expert_step] [--onnx_dir DIR] [--out audit.json]
"""
import argparse, collections, hashlib, json, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--stages", default="vision,prefix,expert_step")
ap.add_argument("--out", default=None)
ap.add_argument("--onnx_dir", default=None, help="the ONNX graphs the engines were built from (weight-GEMM census)")
a = ap.parse_args()
GEMM_TYPES = re.compile(r"gemm|matrixmultiply|convolution|conv", re.I)
WARN = {"no_implementation": re.compile(r"could not find any implementation", re.I),
        "missing_scale": re.compile(r"missing scale|no scale|dynamic range.*(not|missing)|set the dynamic range", re.I),
        "qdq_unfused": re.compile(r"(unfused|could not fuse|cannot fuse).*(quantiz|q/?dq)|(quantiz|q/?dq).*(unfused|could not fuse|cannot fuse)", re.I),
        "calib_cache_read": re.compile(r"calibration cache|Reading Calibration Cache|calibration.*cache", re.I),
        "int8_deprecated": re.compile(r"deprecat", re.I)}


def weight_gemms(path):
    import onnx
    m = onnx.load(path, load_external_data=False)
    init = {i.name for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    out = set()
    for n in m.graph.node:
        if n.op_type in ("MatMul", "Gemm") and len(n.input) > 1:
            t = n.input[1]
            p = prod.get(t)
            while p is not None and p.op_type in ("DequantizeLinear", "QuantizeLinear", "Cast", "Transpose"):
                t = p.input[0]; p = prod.get(t)
            if t in init:
                out.add(n.name)
    return out


def dtype(x):
    t = (x or "").lower()
    for k in ("int8", "half", "float", "bf16", "int32", "fp8"):
        if k in t:
            return k
    return t[:20] or "?"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


rep = {}
for d in a.dirs:
    rd = {}
    for s in a.stages.split(","):
        lj, plan, blog = (os.path.join(d, f"{s}.{x}") for x in ("layers.json", "plan", "build.log"))
        if not os.path.exists(plan):
            rd[s] = {"missing": True}
            continue
        r = {"plan_mb": round(os.path.getsize(plan) / 2**20, 1), "plan_sha256": sha256(plan)}
        if os.path.exists(lj):
            L = json.load(open(lj))
            L = L["Layers"] if isinstance(L, dict) else L
            L = [x for x in L if isinstance(x, dict)]
            kinds = collections.Counter(x.get("LayerType", "?") for x in L)
            g = [x for x in L if GEMM_TYPES.search(x.get("LayerType", "") or "")]
            act = collections.Counter(dtype(x["Inputs"][0].get("Format/Datatype")) if x.get("Inputs") else "?" for x in g)
            wt = collections.Counter(dtype(x["Inputs"][1].get("Format/Datatype")) if len(x.get("Inputs", [])) > 1 else "const" for x in g)
            covered = collections.Counter()
            for x in g:
                n = len(re.findall(r"\[ONNX Layer: ", x.get("Metadata", "") or ""))
                covered[dtype(x["Inputs"][0].get("Format/Datatype")) if x.get("Inputs") else "?"] += n
            r.update({"layers": len(L), "layer_types": dict(kinds.most_common(12)), "gemm_layers": len(g), "gemm_act_dtype": dict(act),
                      "gemm_w_dtype": dict(wt), "onnx_nodes_in_gemms_by_act_dtype": dict(covered),
                      "quantize_layers": sum(v for k, v in kinds.items() if re.search(r"quantiz", k, re.I)),
                      "reformat_layers": kinds.get("Reformat", 0)})
            # every layer, by precision: Int8 if any input is Int8 or the tactic is an i8 kernel
            I8TAC = re.compile(r"_i8|i8i8|int8", re.I)

            def prec(x):
                ins = [dtype(i.get("Format/Datatype")) for i in x.get("Inputs", [])]
                if "int8" in ins or I8TAC.search(x.get("TacticName", "") or ""):
                    return "int8"
                return "half" if "half" in ins else ("float" if "float" in ins else "other")

            def is_conv(x):
                return bool(re.search(r"conv", " ".join(str(x.get(k, "") or "") for k in ("LayerType", "TacticName", "Name")), re.I))
            gl = [x for x in L if re.search(r"(?i:gemm|conv)|_Fc", (x.get("TacticName", "") or "") + " " + (x.get("Name", "") or ""))]
            r["gemm_like_layers_by_prec"] = dict(collections.Counter(prec(x) for x in gl))
            r["int8_gemms"] = sum(1 for x in gl if prec(x) == "int8")  # GEMM-like layers incl. convolutions
            r["int8_conv_layers"] = sum(1 for x in gl if prec(x) == "int8" and is_conv(x))
            r["int8_gemms_excl_conv"] = r["int8_gemms"] - r["int8_conv_layers"]
            # tactic census over the GEMM-like list (Myelin puts INT8 GEMMs in LayerType "fusion", so LayerType alone misses them)
            r["gemm_int8_tactics"] = sum(1 for x in gl if I8TAC.search(x.get("TacticName", "") or ""))
            r["int8_input_non_i8_tactic"] = sum(1 for x in gl if "int8" in [dtype(i.get("Format/Datatype")) for i in x.get("Inputs", [])]
                                                and not I8TAC.search(x.get("TacticName", "") or ""))
            if a.onnx_dir:
                wg = weight_gemms(os.path.join(a.onnx_dir, f"{s}.onnx"))
                where = {}
                for x in gl:  # GEMM-like layers only (elementwise kernels also list the bias-add "node_linear_*" names)
                    for nm in re.findall(r"ONNX Layer: ([^\]\x1e\x1f]+)\]", x.get("Metadata", "") or ""):
                        if nm in wg and where.get(nm) != "int8":
                            where[nm] = prec(x)
                c = collections.Counter(where.values())
                r["weight_gemms"] = {"onnx_total": len(wg), "found": len(where), **{f"in_{k}": v for k, v in c.items()}}
            n_int8 = r["weight_gemms"].get("in_int8", 0) if a.onnx_dir else r["int8_gemms_excl_conv"]
            r["label_basis"] = "onnx weight GEMMs in INT8 layers" if a.onnx_dir else "GEMM-like layers excl. conv"
            r["label"] = "INT8" if n_int8 > 0 else ("conv-only INT8" if r["int8_conv_layers"] > 0 else "not INT8")
        if os.path.exists(blog):
            txt = open(blog, errors="replace").read()
            r["build_warnings"] = {k: len(p.findall(txt)) for k, p in WARN.items()}
            m = re.search(r"Engine built in ([\d.]+) sec", txt)
            r["build_sec"] = float(m.group(1)) if m else None
            r["build_passed"] = "PASSED" in txt[-2000:]
        rd[s] = r
    rep[d] = rd
    print(d, json.dumps({s: {k: v.get(k) for k in ("label", "int8_gemms", "int8_conv_layers", "weight_gemms", "gemm_int8_tactics",
                                                                      "int8_input_non_i8_tactic", "plan_mb", "reformat_layers")}
                         for s, v in rd.items()}), flush=True)
if a.out:
    json.dump(rep, open(a.out, "w"), indent=1)
sys.exit(0)
