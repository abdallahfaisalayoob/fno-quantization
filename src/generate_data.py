"""
generate_data.py
================

Make the training/validation/test data for the project (Phase 3).

Each example is a pair:
    input  = a random starting shape  u(x, 0)   (256 numbers)
    output = the shape one second later u(x, 1)   (256 numbers)

We use our own validated pseudo-spectral solver (see burgers_solver.py, proven
correct in validate_solver.py). We deliberately use the SAME solver that we will
later time as the "classical baseline", so the fairness comparison in later
phases is apples-to-apples: the model is asked to replace exactly the solver that
produced its training data.

Choices (and why), in plain language:
  - Resolution N = 256. The solution at t=1 is very smooth, so 256 grid points
    capture it essentially exactly (error ~1e-12, shown in validation). 256 is
    also one of the resolutions used in the original FNO paper, and it is small,
    which suits our later "edge / small model" story.
  - Viscosity nu = 0.1, target time t = 1, periodic boundaries: exactly the FNO
    paper's Burgers setup.
  - 1000 training, 100 validation, 200 test pairs. A few thousand total, as the
    project asks. The three sets never share an example (we draw them from one
    random stream in sequence, then split).
  - One fixed master seed, so anyone re-running this gets the identical dataset.

The random seeds used for MODEL training (3 of them, for mean +/- std) are a
separate matter handled in later phases. Here we fix ONE dataset so the learning
task itself is fixed.

Run:  python3 src/generate_data.py
Output: data/burgers_train.npz, data/burgers_val.npz, data/burgers_test.npz
        figures/phase3_data_samples.png  (a few example pairs to eyeball)
"""

import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from burgers_solver import sample_grf, solve_burgers, cole_hopf_exact, grid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
FIG_DIR = os.path.join(HERE, "..", "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ---- Fixed configuration (change here, nowhere else) ----
N = 256
NU = 0.1
T_FINAL = 1.0
N_STEPS = 2000          # solver time steps; validation showed error ~5e-10 here
N_TRAIN, N_VAL, N_TEST = 1000, 100, 200
MASTER_SEED = 42


def main():
    rng = np.random.default_rng(MASTER_SEED)
    total = N_TRAIN + N_VAL + N_TEST

    print(f"Generating {total} (start -> +1s) pairs at resolution N={N} ...")
    t0 = time.time()
    u0 = sample_grf(N, total, rng)                       # all starting shapes
    uT = solve_burgers(u0, nu=NU, t_final=T_FINAL, n_steps=N_STEPS)  # solutions
    dt = time.time() - t0
    print(f"  done in {dt:.1f} s  ({1000*dt/total:.2f} ms per pair, batched)")

    # ---- Integrity check: compare a subset to the exact Cole-Hopf answer key ----
    n_check = 100
    uT_exact = cole_hopf_exact(u0[:n_check], nu=NU, t_final=T_FINAL)
    errs = np.array([
        np.linalg.norm(uT[i] - uT_exact[i]) / np.linalg.norm(uT_exact[i])
        for i in range(n_check)
    ])
    print(f"  integrity check vs exact Cole-Hopf (first {n_check}): "
          f"mean rel L2 = {errs.mean():.2e}, max = {errs.max():.2e}")
    assert errs.max() < 1e-5, "Generated data disagrees with the exact solution!"

    # ---- Split into disjoint train / val / test ----
    x = grid(N)
    sl_train = slice(0, N_TRAIN)
    sl_val = slice(N_TRAIN, N_TRAIN + N_VAL)
    sl_test = slice(N_TRAIN + N_VAL, total)

    meta = dict(N=N, nu=NU, t_final=T_FINAL, n_steps=N_STEPS,
                master_seed=MASTER_SEED, solver="pseudo-spectral IF-RK4")

    for name, sl in [("train", sl_train), ("val", sl_val), ("test", sl_test)]:
        out = os.path.join(DATA_DIR, f"burgers_{name}.npz")
        np.savez_compressed(out, x=x, u0=u0[sl], uT=uT[sl], **meta)
        print(f"  saved {name:5s}: {uT[sl].shape[0]:4d} pairs -> "
              f"{os.path.normpath(out)}")

    # ---- A picture of a few example pairs, to eyeball that they look sensible ----
    # The t=1 solution is ~60x smaller than the start (strong viscous damping at
    # nu=0.1), so we draw it on its own right-hand axis to make its shape visible.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, i in zip(axes, [0, 1, 2]):
        l1, = ax.plot(x, u0[i], color="gray", lw=1.6, label="start u(x,0)  [left]")
        ax.set_xlabel("position x")
        ax.set_ylabel("u(x,0)", color="gray")
        ax.tick_params(axis="y", labelcolor="gray")
        ax2 = ax.twinx()
        l2, = ax2.plot(x, uT[i], "b-", lw=2, label="+1s u(x,1)  [right]")
        ax2.set_ylabel("u(x,1)", color="b")
        ax2.tick_params(axis="y", labelcolor="b")
        ax.set_title(f"std(u0)={u0[i].std():.2f} -> std(uT)={uT[i].std():.3f}")
        ax.legend(handles=[l1, l2], fontsize=7, loc="upper right")
    fig.suptitle("FNO Burgers benchmark (nu=0.1): random start (gray) vs "
                 "damped t=1 solution (blue, own scale)")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "phase3_data_samples.png")
    fig.savefig(out, dpi=130)
    print(f"  saved sample figure -> {os.path.normpath(out)}")

    # Quick descriptive stats so the scales are on record
    print(f"\nData scales:  std(u0)={u0.std():.3f}, std(uT)={uT.std():.3f}, "
          f"max|u0|={np.abs(u0).max():.3f}, max|uT|={np.abs(uT).max():.3f}")
    print("Done.")


if __name__ == "__main__":
    main()
