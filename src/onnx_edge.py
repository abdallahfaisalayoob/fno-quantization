"""
onnx_edge.py
============

The edge-deployment benchmark (Phase 5): export the FNO to ONNX, run it on
ONNX Runtime with the CPU execution provider (a realistic stand-in for a
constrained edge device), and measure REAL latency, REAL on-disk size, and
accuracy -- for the full-precision model and for a real INT8 model produced by
ONNX Runtime's own quantizer.

This is the "real measured hardware cost" part of the project (prior work
reported only theoretical FLOPs). We use the ONNX-exportable FNO from
fno_onnx.py, in which the FFT is written as plain real matrices so a standard
runtime can both run and quantize it.

NOTE ON HARDWARE: numbers here come from the cloud CPU. The same script run on
the target laptop (Intel Core Ultra 7 258V) gives that machine's numbers; the
ONNX Runtime model can also be pointed at the laptop's NPU/iGPU via other
execution providers, which is the natural next step.

Run:  python3 src/onnx_edge.py
Output: models/onnx_*.onnx, models/benchmark_onnx.json,
        figures/phase5_tradeoff.png
"""

import json
import os
import time

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from fno import FNO1d
from fno_onnx import build_exportable
from utils import load_split, Normalizer, LpLoss

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "models")
FIG_DIR = os.path.join(HERE, "..", "figures")
SEEDS = [0, 1, 2]


def load_trained(seed):
    ckpt = torch.load(os.path.join(MODEL_DIR, f"fno_seed{seed}.pt"),
                      weights_only=False)
    model = FNO1d(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    xn = Normalizer.__new__(Normalizer)
    xn.mean, xn.std = ckpt["x_norm"]["mean"], ckpt["x_norm"]["std"]
    yn = Normalizer.__new__(Normalizer)
    yn.mean, yn.std = ckpt["y_norm"]["mean"], ckpt["y_norm"]["std"]
    return model, xn, yn


def ort_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # one core: the constrained edge case
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ort_latency(sess, x_np, n_warmup=10, n_runs=100):
    name = sess.get_inputs()[0].name
    for _ in range(n_warmup):
        sess.run(None, {name: x_np})
    ts = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x_np})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts)), float(np.std(ts))


def ort_rel_l2(sess, u0, uT):
    name = sess.get_inputs()[0].name
    loss = LpLoss()
    preds = []
    for i in range(u0.shape[0]):
        out = sess.run(None, {name: u0[i:i+1].numpy()})[0]
        preds.append(torch.tensor(out))
    pred = torch.cat(preds, 0)
    return loss(pred, uT).item()


def export_and_bench(exp, x1, u0_te, uT_te, fp32_path, int8_path):
    """Export one exportable model to ONNX, quantize to INT8, and measure both."""
    torch.onnx.export(
        exp, (u0_te[:1],), fp32_path, dynamo=False, opset_version=17,
        input_names=["u0"], output_names=["uT"],
        dynamic_axes={"u0": {0: "batch"}, "uT": {0: "batch"}})
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

    s32, s8 = ort_session(fp32_path), ort_session(int8_path)
    l32, l8 = ort_latency(s32, x1), ort_latency(s8, x1)
    return dict(
        fp32_rell2=ort_rel_l2(s32, u0_te, uT_te), fp32_mb=os.path.getsize(fp32_path) / 1e6,
        fp32_ms=l32[0], fp32_ms_std=l32[1],
        int8_rell2=ort_rel_l2(s8, u0_te, uT_te), int8_mb=os.path.getsize(int8_path) / 1e6,
        int8_ms=l8[0], int8_ms_std=l8[1])


def main():
    u0_te, uT_te = load_split(DATA_DIR, "test")
    x1 = u0_te[:1].numpy()

    # Two formulations of the spectral layer: the natural "einsum" (which ONNX's
    # INT8 quantizer ignores) and the "matmul" recipe (which it quantizes).
    forms = {"einsum": False, "matmul": True}
    rows = {f: [] for f in forms}

    for seed in SEEDS:
        model, xn, yn = load_trained(seed)
        for fname, as_mm in forms.items():
            exp = build_exportable(model, xn, yn, spectral_as_matmul=as_mm)
            fp32_path = os.path.join(MODEL_DIR, f"onnx_{fname}_fp32_seed{seed}.onnx")
            int8_path = os.path.join(MODEL_DIR, f"onnx_{fname}_int8_seed{seed}.onnx")
            r = export_and_bench(exp, x1, u0_te, uT_te, fp32_path, int8_path)
            r["seed"] = seed
            rows[fname].append(r)
            print(f"[seed {seed}][{fname:6s}] FP32 {r['fp32_rell2']:.5f} relL2 "
                  f"{r['fp32_mb']:.2f}MB {r['fp32_ms']:.2f}ms  ->  "
                  f"INT8 {r['int8_rell2']:.5f} relL2 {r['int8_mb']:.2f}MB "
                  f"{r['int8_ms']:.2f}ms")

    def agg(form, key):
        a = np.array([r[key] for r in rows[form]])
        return float(a.mean()), float(a.std())

    summary = {}
    print("\n=== ONNX edge benchmark (mean over seeds, 1 CPU thread) ===")
    for fname in forms:
        s = {k: agg(fname, k) for k in
             ["fp32_rell2", "fp32_mb", "fp32_ms", "int8_rell2", "int8_mb", "int8_ms"]}
        summary[fname] = s
        print(f"  [{fname}] FP32 {s['fp32_mb'][0]:.2f}MB {s['fp32_ms'][0]:.2f}ms "
              f"-> INT8 {s['int8_mb'][0]:.2f}MB {s['int8_ms'][0]:.2f}ms "
              f"(relL2 {s['int8_rell2'][0]:.5f}); "
              f"size x{s['fp32_mb'][0]/s['int8_mb'][0]:.1f}, "
              f"speed x{s['fp32_ms'][0]/s['int8_ms'][0]:.2f}")

    out = os.path.join(MODEL_DIR, "benchmark_onnx.json")
    with open(out, "w") as f:
        json.dump({"per_seed": rows, "summary": summary}, f, indent=2)
    print(f"saved -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
