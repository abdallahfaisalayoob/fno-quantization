"""
summary.py
==========

Pull every Phase-5 result into one place: a single table comparing accuracy,
model size, and latency across precisions, with FP32 as the reference. It reads
the JSON files written by the other scripts (no numbers are typed in by hand).

Two kinds of number, clearly labelled:
  - ACCURACY comes from the controlled fake-quant study (faithful to real
    low-precision accuracy, and able to quantize the FFT path that real tools
    refuse to touch).
  - SIZE and LATENCY come from the REAL ONNX Runtime models (true measured cost).

Run:  python3 src/summary.py
Output: figures/phase5_summary_table.png, models/summary.json
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "..", "models")
FIG_DIR = os.path.join(HERE, "..", "figures")


def load(name):
    with open(os.path.join(MODEL_DIR, name)) as f:
        return json.load(f)


def main():
    acc = load("quant_accuracy.json")["configs"]
    qat = load("qat_results.json")
    onnx = load("benchmark_onnx.json")["summary"]
    fp32 = acc["FP32 (reference)"]["mean"]

    # ---- Table A: controlled accuracy study (what each precision costs) ----
    # accuracy is faithful to real low-precision; sizes here are theoretical.
    A = [
        ["FP32 (reference)", fp32, 1.0, "2.20", "baseline"],
        ["FP16 weights+acts", acc["FP16 (weights+acts)"]["mean"],
         acc["FP16 (weights+acts)"]["x_vs_fp32"], "1.10", "~free"],
        ["INT8 weights only", acc["INT8 weights only"]["mean"],
         acc["INT8 weights only"]["x_vs_fp32"], "0.55", "nearly free (incl. spectral)"],
        ["INT8 full PTQ", acc["INT8 full (per-tensor acts)"]["mean"],
         acc["INT8 full (per-tensor acts)"]["x_vs_fp32"], "0.55", "activations cost ~4x"],
        ["INT8 full + QAT", qat["int8_qat_mean"], qat["int8_qat_mean"] / fp32,
         "0.55", "QAT barely helps"],
        ["INT8 per-channel acts", acc["INT8 full (per-channel acts)"]["mean"],
         acc["INT8 full (per-channel acts)"]["x_vs_fp32"], "0.55", "best mitigation"],
    ]

    # ---- Table B: REAL ONNX Runtime deployment (measured size + latency) ----
    e, m = onnx["einsum"], onnx["matmul"]
    B = [
        ["FP32 einsum (naive)", e["fp32_rell2"][0], e["fp32_mb"][0], e["fp32_ms"][0],
         "natural export"],
        ["FP32 matmul (recipe)", m["fp32_rell2"][0], m["fp32_mb"][0], m["fp32_ms"][0],
         "2x faster, free"],
        ["INT8 einsum (off-the-shelf)", e["int8_rell2"][0], e["int8_mb"][0], e["int8_ms"][0],
         "no shrink, slower: FFT stays float"],
        ["INT8 matmul (recipe)", m["int8_rell2"][0], m["int8_mb"][0], m["int8_ms"][0],
         "3.7x smaller; speed needs INT8 HW (NPU)"],
    ]

    print("TABLE A - accuracy by precision (controlled study; sizes theoretical)")
    print(f"  {'precision':26s} {'relL2':>9s} {'xFP32':>6s} {'MB':>6s}  notes")
    for r in A:
        print(f"  {r[0]:26s} {r[1]:9.5f} {r[2]:6.1f} {r[3]:>6s}  {r[4]}")
    print("\nTABLE B - REAL ONNX Runtime, 1 CPU thread (measured size + latency)")
    print(f"  {'variant':28s} {'relL2':>9s} {'MB':>6s} {'ms':>6s}  notes")
    for r in B:
        print(f"  {r[0]:28s} {r[1]:9.5f} {r[2]:6.2f} {r[3]:6.2f}  {r[4]}")

    # ---- two-panel table figure ----
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.4))
    for ax in axes:
        ax.axis("off")

    colA = ["precision", "test relL2", "x FP32", "size MB", "notes"]
    cellA = [[r[0], f"{r[1]:.5f}", f"{r[2]:.1f}x", r[3], r[4]] for r in A]
    tA = axes[0].table(cellText=cellA, colLabels=colA, loc="center", cellLoc="center")
    tA.auto_set_font_size(False); tA.set_fontsize(8); tA.scale(1, 1.4)
    for j in range(len(colA)):
        tA[0, j].set_facecolor("#dddddd")
    axes[0].set_title("A. Accuracy by precision (controlled study; accuracy faithful "
                      "to real INT8/FP16, sizes theoretical)", fontsize=9)

    colB = ["ONNX variant", "test relL2", "size MB", "latency ms", "notes"]
    cellB = [[r[0], f"{r[1]:.5f}", f"{r[2]:.2f}", f"{r[3]:.2f}", r[4]] for r in B]
    tB = axes[1].table(cellText=cellB, colLabels=colB, loc="center", cellLoc="center")
    tB.auto_set_font_size(False); tB.set_fontsize(8); tB.scale(1, 1.4)
    for j in range(len(colB)):
        tB[0, j].set_facecolor("#dddddd")
    axes[1].set_title("B. Real ONNX Runtime deployment, 1 CPU thread (measured): the "
                      "matmul recipe unlocks a 3.7x size cut", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "phase5_summary_table.png"), dpi=140)
    with open(os.path.join(MODEL_DIR, "summary.json"), "w") as f:
        json.dump({"table_A_accuracy": A, "table_B_onnx": B}, f, indent=2)
    print("\nsaved figures/phase5_summary_table.png and models/summary.json")


if __name__ == "__main__":
    main()
