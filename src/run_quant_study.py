"""
run_quant_study.py
==================

The accuracy half of the quantization study (Phase 5). For every trained seed it
measures the test relative-L2 error of the FNO under each precision setting, then
reports the mean +/- standard deviation across seeds. It also sweeps the
activation bit-width to show the smooth precision/accuracy trade-off, and makes
two figures.

These accuracy numbers use "fake quantization" (round to the target precision and
back, computing in FP32). That faithfully matches what a real INT8/FP16 model
would compute, while letting us quantize parts that real tools refuse to touch
(the FFT and the complex Fourier weights) — which is the whole point of the study.

The REAL latency and on-disk size of a true INT8 model are measured separately,
with ONNX Runtime, in onnx_edge.py.

Run:  python3 src/run_quant_study.py
Output: models/quant_accuracy.json, figures/phase5_accuracy_bars.png,
        figures/phase5_bitwidth_sweep.png
"""

import json
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fno import FNO1d
from utils import load_split, Normalizer, LpLoss
from quantize import QuantizedFNO, quantize_fno_weights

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


def rel_l2_of(predict_model, xn, yn, u0, uT):
    loss = LpLoss()
    with torch.no_grad():
        pred = yn.decode(predict_model(xn.encode(u0)))
    return loss(pred, uT).item()


# Each config is a function building the model to evaluate from a base FP32 model.
CONFIGS = {
    "FP32 (reference)":
        lambda m: m,
    "FP16 (weights+acts)":
        lambda m: QuantizedFNO(m, precision="fp16", quant_acts=True),
    "INT8 weights only":
        lambda m: QuantizedFNO(m, quant_weights=True, quant_acts=False),
    "INT8 full (per-tensor acts)":
        lambda m: QuantizedFNO(m, quant_weights=True, quant_acts=True,
                               quant_fft_io=True, act_per_channel=False),
    "INT8 full, FFT out kept float":
        lambda m: QuantizedFNO(m, quant_weights=True, quant_acts=True,
                               quant_fft_io=False, act_per_channel=False),
    "INT8 full (per-channel acts)":
        lambda m: QuantizedFNO(m, quant_weights=True, quant_acts=True,
                               quant_fft_io=True, act_per_channel=True),
}


def main():
    u0, uT = load_split(DATA_DIR, "test")

    # ---- main config table, per seed ----
    per_seed = {name: [] for name in CONFIGS}
    for seed in SEEDS:
        model, xn, yn = load_trained(seed)
        for name, build in CONFIGS.items():
            per_seed[name].append(rel_l2_of(build(model), xn, yn, u0, uT))

    print("=" * 64)
    print("Accuracy under each precision (test relative-L2, mean +/- std over "
          f"{len(SEEDS)} seeds)")
    print("=" * 64)
    summary = {}
    fp32_mean = np.mean(per_seed["FP32 (reference)"])
    for name in CONFIGS:
        arr = np.array(per_seed[name])
        summary[name] = {"mean": float(arr.mean()), "std": float(arr.std()),
                         "x_vs_fp32": float(arr.mean() / fp32_mean)}
        print(f"  {name:32s}: {arr.mean():.5f} +/- {arr.std():.5f}   "
              f"({arr.mean()/fp32_mean:5.1f}x FP32)")

    # ---- activation bit-width sweep, per seed ----
    bits_list = [4, 6, 8, 10, 12, 16]
    sweep = {b: [] for b in bits_list}
    for seed in SEEDS:
        model, xn, yn = load_trained(seed)
        for b in bits_list:
            qm = QuantizedFNO(model, quant_weights=False, quant_acts=True,
                              quant_fft_io=True, act_bits=b)
            sweep[b].append(rel_l2_of(qm, xn, yn, u0, uT))
    sweep_mean = {b: float(np.mean(sweep[b])) for b in bits_list}
    sweep_std = {b: float(np.std(sweep[b])) for b in bits_list}

    # ---- save numbers ----
    out = os.path.join(MODEL_DIR, "quant_accuracy.json")
    with open(out, "w") as f:
        json.dump({"configs": summary,
                   "activation_bitwidth_sweep_mean": sweep_mean,
                   "activation_bitwidth_sweep_std": sweep_std,
                   "seeds": SEEDS}, f, indent=2)
    print(f"\nsaved -> {os.path.normpath(out)}")

    # ---- figure 1: bar chart of configs ----
    names = list(CONFIGS.keys())
    means = [summary[n]["mean"] for n in names]
    stds = [summary[n]["std"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#444", "#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd"]
    ax.bar(range(len(names)), means, yerr=stds, color=colors, capsize=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("test relative-L2 (log scale)")
    ax.set_title("FNO accuracy under quantization (mean +/- std, 3 seeds)\n"
                 "FP16 and INT8 weights are ~free; per-sample INT8 activations cost ~4x")
    for i, (mn, sd) in enumerate(zip(means, stds)):
        ax.text(i, mn * 1.15, f"{mn:.4f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "phase5_accuracy_bars.png"), dpi=130)

    # ---- figure 2: activation bit-width sweep ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bs = bits_list
    mn = [sweep_mean[b] for b in bs]
    sd = [sweep_std[b] for b in bs]
    ax.errorbar(bs, mn, yerr=sd, marker="o", capsize=4, label="quantized acts")
    ax.axhline(fp32_mean, color="k", ls="--", label="FP32 reference")
    ax.set_yscale("log")
    ax.set_xlabel("activation bit-width")
    ax.set_ylabel("test relative-L2 (log scale)")
    ax.set_title("Accuracy vs activation precision\n(INT8 costs ~4x; "
                 "~12-bit is near-lossless; below 8-bit degrades fast)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "phase5_bitwidth_sweep.png"), dpi=130)
    print("saved figures -> phase5_accuracy_bars.png, phase5_bitwidth_sweep.png")


if __name__ == "__main__":
    main()
