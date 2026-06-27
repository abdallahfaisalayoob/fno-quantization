"""
eval_plots.py
=============

Draw the trained FP32 FNO's predictions against the true answers, so we can see
(not just measure) that the model works. Phase 5 will extend this to overlay the
quantized model's predictions too.

Usage:  python3 src/eval_plots.py
Output: figures/phase4_predictions.png
"""

import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fno import FNO1d
from utils import load_split, Normalizer, LpLoss

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "models")
FIG_DIR = os.path.join(HERE, "..", "figures")


def load_model_and_norms(seed=0):
    ckpt = torch.load(os.path.join(MODEL_DIR, f"fno_seed{seed}.pt"),
                      weights_only=False)
    model = FNO1d(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    # rebuild normalizers from saved stats
    xn = Normalizer.__new__(Normalizer)
    xn.mean, xn.std = ckpt["x_norm"]["mean"], ckpt["x_norm"]["std"]
    yn = Normalizer.__new__(Normalizer)
    yn.mean, yn.std = ckpt["y_norm"]["mean"], ckpt["y_norm"]["std"]
    return model, xn, yn


def main(seed=0):
    u0_te, uT_te = load_split(DATA_DIR, "test")
    model, xn, yn = load_model_and_norms(seed)
    loss_fn = LpLoss()

    with torch.no_grad():
        pred = yn.decode(model(xn.encode(u0_te)))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, i in zip(axes, [0, 1, 2]):
        x = np.linspace(0, 1, u0_te.shape[1], endpoint=False)
        ax.plot(x, uT_te[i, :, 0], "k-", lw=2.5, label="true u(x,1)")
        ax.plot(x, pred[i, :, 0], "r--", lw=1.5, label="FNO prediction")
        err = loss_fn(pred[i:i+1], uT_te[i:i+1]).item()
        ax.set_title(f"test case {i}:  relative L2 = {err:.4f}")
        ax.set_xlabel("position x")
        ax.set_ylabel("u(x, 1)")
        ax.legend(fontsize=8)
    overall = loss_fn(pred, uT_te).item()
    fig.suptitle(f"FP32 FNO predictions vs truth (seed {seed}) — "
                 f"overall test relative L2 = {overall:.4f}")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "phase4_predictions.png")
    fig.savefig(out, dpi=130)
    print(f"overall test rel-L2 = {overall:.4f}; saved -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
