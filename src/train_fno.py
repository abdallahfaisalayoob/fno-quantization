"""
train_fno.py
============

Train the small FP32 (full-precision) FNO on the Burgers data — the "before"
model that the whole quantization study is measured against (Phase 4).

What it does, in order:
  1. Load the train / val / test data.
  2. Work out normalizers from the TRAIN set only (so we never peek at test).
  3. Train the FNO with the relative-L2 loss (the paper's loss and metric).
  4. Keep the model that did best on the validation set.
  5. Report: parameter count, final TEST relative-L2 error, and training time.
  6. Save the trained model and a JSON of the metrics.

Reproducibility: pass --seed. We train several seeds (Phase 4/5 ask for mean +/-
std over >=3 seeds), each writing its own model file and metrics.

Usage:
  python3 src/train_fno.py --seed 0 --epochs 300
"""

import argparse
import json
import os
import time

import torch
from torch.utils.data import TensorDataset, DataLoader

from fno import FNO1d, count_parameters
from utils import LpLoss, Normalizer, set_seed, load_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(model, x_norm, y_norm, u0, uT, batch=64):
    """Average relative-L2 error of the model over a dataset (in real units)."""
    loss_fn = LpLoss()
    model.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, u0.shape[0], batch):
            xb = x_norm.encode(u0[i : i + batch])         # feed normalized input
            pred = model(xb)
            pred = y_norm.decode(pred)                    # back to real units
            errs.append(loss_fn(pred, uT[i : i + batch]).item() * min(batch, u0.shape[0] - i))
    return sum(errs) / u0.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--width", type=int, default=64)
    args = ap.parse_args()

    set_seed(args.seed)

    # 1. Data
    u0_tr, uT_tr = load_split(DATA_DIR, "train")
    u0_va, uT_va = load_split(DATA_DIR, "val")
    u0_te, uT_te = load_split(DATA_DIR, "test")

    # 2. Normalizers from TRAIN only
    x_norm = Normalizer(u0_tr)
    y_norm = Normalizer(uT_tr)

    train_ds = TensorDataset(x_norm.encode(u0_tr), y_norm.encode(uT_tr))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)

    # 3. Model + optimizer
    model = FNO1d(modes=args.modes, width=args.width)
    n_params = count_parameters(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = LpLoss()

    print(f"[seed {args.seed}] FNO with {n_params:,} parameters; "
          f"training {args.epochs} epochs on CPU ...")

    best_val = float("inf")
    best_state = None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)   # both normalized -> O(1) numbers
            loss.backward()
            opt.step()
            running += loss.item() * xb.shape[0]
        sched.step()
        train_err = running / len(train_ds)

        val_err = evaluate(model, x_norm, y_norm, u0_va, uT_va)
        if val_err < best_val:
            best_val = val_err
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch:4d}  train rel-L2 {train_err:.4f}  "
                  f"val rel-L2 {val_err:.4f}  (best {best_val:.4f})")
    train_time = time.time() - t0

    # 4. Restore the best-on-validation model and score the test set
    model.load_state_dict(best_state)
    test_err = evaluate(model, x_norm, y_norm, u0_te, uT_te)

    print(f"[seed {args.seed}] DONE in {train_time:.0f}s  "
          f"|  test rel-L2 = {test_err:.4f}  |  best val = {best_val:.4f}")

    # 5. Save model (+ the normalizer stats it needs) and metrics
    ckpt = {
        "model_state": model.state_dict(),
        "x_norm": x_norm.state(),
        "y_norm": y_norm.state(),
        "config": {"modes": args.modes, "width": args.width},
        "seed": args.seed,
    }
    torch.save(ckpt, os.path.join(MODEL_DIR, f"fno_seed{args.seed}.pt"))

    metrics = {
        "seed": args.seed,
        "n_params": n_params,
        "epochs": args.epochs,
        "train_time_s": train_time,
        "test_rel_l2": test_err,
        "best_val_rel_l2": best_val,
    }
    with open(os.path.join(MODEL_DIR, f"metrics_seed{args.seed}.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
