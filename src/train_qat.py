"""
train_qat.py
============

Quantization-aware training (QAT): the project says, if plain INT8 (PTQ) loses
too much accuracy, fine-tune the model so it copes with INT8 and report the
recovery. Our PTQ result loses ~18x, so this is exactly that step.

What we do:
  1. Warm-start from the already-trained FP32 model (seed-matched).
  2. Fine-tune it for a few epochs with INT8 fake-quantization (weights AND
     activations) simulated in the forward pass, using the straight-through trick
     so gradients still flow. The model learns weights that survive INT8.
  3. Score the result the SAME way the deployed INT8 model is scored (static
     per-tensor INT8 activations) and compare to the PTQ number.

We run all seeds and report mean +/- std.

Run:  python3 src/train_qat.py --epochs 40
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from fno import FNO1d
from utils import LpLoss, Normalizer, set_seed, load_split
from quantize import QATModel, QuantizedFNO

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "models")


def load_trained(seed):
    ckpt = torch.load(os.path.join(MODEL_DIR, f"fno_seed{seed}.pt"),
                      weights_only=False)
    model = FNO1d(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    xn = Normalizer.__new__(Normalizer)
    xn.mean, xn.std = ckpt["x_norm"]["mean"], ckpt["x_norm"]["std"]
    yn = Normalizer.__new__(Normalizer)
    yn.mean, yn.std = ckpt["y_norm"]["mean"], ckpt["y_norm"]["std"]
    return model, xn, yn, ckpt["config"]


def deployed_int8_error(model, xn, yn, u0, uT):
    """Score a model exactly as the deployed per-tensor INT8 model is scored."""
    qm = QuantizedFNO(model, quant_weights=True, quant_acts=True,
                      quant_fft_io=True, act_per_channel=False)
    loss = LpLoss()
    with torch.no_grad():
        pred = yn.decode(qm(xn.encode(u0)))
    return loss(pred, uT).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()

    u0_tr, uT_tr = load_split(DATA_DIR, "train")
    u0_te, uT_te = load_split(DATA_DIR, "test")
    loss_fn = LpLoss()

    results = []
    for seed in [0, 1, 2]:
        set_seed(seed)
        model, xn, yn, cfg = load_trained(seed)

        before = deployed_int8_error(model, xn, yn, u0_te, uT_te)

        ds = TensorDataset(xn.encode(u0_tr), yn.encode(uT_tr))
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True)

        qat = QATModel(model, w_bits=8, a_bits=8, per_channel=True)
        opt = torch.optim.Adam(qat.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        for epoch in range(args.epochs):
            qat.train()
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(qat(xb), yb)
                loss.backward()
                opt.step()
            sched.step()

        after = deployed_int8_error(model, xn, yn, u0_te, uT_te)
        print(f"[seed {seed}] INT8 PTQ {before:.5f}  ->  INT8 after QAT {after:.5f}  "
              f"(recovered {before/after:.1f}x)")
        results.append({"seed": seed, "int8_ptq": before, "int8_qat": after})

        # save the QAT-improved weights
        ckpt = {"model_state": model.state_dict(), "x_norm": xn.state(),
                "y_norm": yn.state(), "config": cfg, "seed": seed}
        torch.save(ckpt, os.path.join(MODEL_DIR, f"fno_qat_seed{seed}.pt"))

    ptq = np.array([r["int8_ptq"] for r in results])
    qat = np.array([r["int8_qat"] for r in results])
    print("\n=== QAT recovery (mean +/- std over 3 seeds) ===")
    print(f"  INT8 PTQ : {ptq.mean():.5f} +/- {ptq.std():.5f}")
    print(f"  INT8 QAT : {qat.mean():.5f} +/- {qat.std():.5f}")
    out = os.path.join(MODEL_DIR, "qat_results.json")
    with open(out, "w") as f:
        json.dump({"per_seed": results,
                   "int8_ptq_mean": float(ptq.mean()), "int8_ptq_std": float(ptq.std()),
                   "int8_qat_mean": float(qat.mean()), "int8_qat_std": float(qat.std())},
                  f, indent=2)
    print(f"saved -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
