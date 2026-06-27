"""
validate_solver.py
==================

Proof that our Burgers' solver and our random-field generator are correct,
BEFORE we trust them to make training data (Phase 3 of the project).

It runs four checks and saves one figure (figures/phase3_validation.png):

  1. Accuracy vs an exact answer key.
     We solve many random cases with the pseudo-spectral solver and compare to
     the exact Cole-Hopf solution. A tiny relative error means the solver is
     right. ("Relative L2 error" = size of the mistake divided by size of the
     true answer; 0 is perfect.)

  2. Time-step convergence.
     We re-solve one case with more and more time steps and watch the error
     shrink. RK4 (our time recipe) should improve by about 4th order: halving
     the step size cuts the error by roughly 16x, until it hits the machine
     round-off floor.

  3. Space (grid) convergence.
     We re-solve one case on finer and finer grids and show the answer stops
     changing. This proves a modest grid is already enough.

  4. Random-field spectrum.
     We generate many starting shapes and measure how much energy sits at each
     frequency, then compare to the target recipe from the FNO paper. A match
     means our generator really is the paper's random field.

Run:  python3 src/validate_solver.py
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # no screen needed; we save to a file
import matplotlib.pyplot as plt

from burgers_solver import (
    sample_grf,
    solve_burgers,
    cole_hopf_exact,
    grf_target_spectrum,
    spectral_project,
    grid,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def rel_l2(a, b):
    """Relative L2 error between arrays a (estimate) and b (truth)."""
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def check_accuracy(N=256, n_cases=50, n_steps=2000, seed=0):
    """Check 1: solver vs exact Cole-Hopf on many random cases."""
    rng = np.random.default_rng(seed)
    u0 = sample_grf(N, n_cases, rng)
    u_solver = solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=n_steps)
    u_exact = cole_hopf_exact(u0, nu=0.1, t_final=1.0)
    # per-case relative error
    errs = np.array([rel_l2(u_solver[i], u_exact[i]) for i in range(n_cases)])
    return u0, u_solver, u_exact, errs


def check_time_convergence(N=256, seed=1, step_list=(125, 250, 500, 1000, 2000, 4000)):
    """Check 2: error vs number of time steps (RK4 should be ~4th order)."""
    rng = np.random.default_rng(seed)
    u0 = sample_grf(N, 1, rng)
    u_exact = cole_hopf_exact(u0, nu=0.1, t_final=1.0)
    errs = []
    for ns in step_list:
        u_solver = solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=ns)
        errs.append(rel_l2(u_solver[0], u_exact[0]))
    return np.array(step_list), np.array(errs)


def check_space_convergence(seed=2, N_list=(32, 64, 128, 256, 512), N_ref=4096,
                            n_steps=8000):
    """
    Check 3: solve the SAME starting shape on coarser and finer grids and
    compare each to a high-resolution reference. As the grid gets finer the
    answer should stop changing, proving a modest grid already resolves the
    problem.

    Both the starting shape and the reference solution are moved to each test
    grid by SPECTRAL projection (dropping the frequencies the coarse grid cannot
    represent). This is the correct, no-aliasing way to compare across grids;
    picking every k-th point instead would fold high frequencies onto low ones
    and report a fake error.
    """
    rng = np.random.default_rng(seed)
    u0_ref = sample_grf(N_ref, 1, rng)[0]
    u_ref = solve_burgers(u0_ref, nu=0.1, t_final=1.0, n_steps=n_steps)

    errs = []
    for N in N_list:
        u0 = spectral_project(u0_ref, N)          # clean coarse starting shape
        u = solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=n_steps)
        ref_on_grid = spectral_project(u_ref, N)  # clean coarse reference answer
        errs.append(rel_l2(u, ref_on_grid))
    return np.array(N_list), np.array(errs)


def check_grf_spectrum(N=256, n_samples=4000, seed=3):
    """
    Check 4: measured energy-per-frequency of generated curves vs the target.
    """
    rng = np.random.default_rng(seed)
    u0 = sample_grf(N, n_samples, sample_rng(rng))
    # power per non-negative frequency, averaged over samples
    coeffs = np.fft.rfft(u0, axis=1) / N  # back to continuous-style coefficients
    measured = np.mean(np.abs(coeffs) ** 2, axis=0)
    modes, lam_target = grf_target_spectrum(N)
    # The pointwise variance contribution doubles the interior modes; match that.
    measured_var = measured.copy()
    measured_var[1:-1] *= 2.0
    lam_for_plot = lam_target.copy()
    lam_for_plot[1:-1] *= 2.0
    return modes, lam_for_plot, measured_var


def sample_rng(rng):
    return rng


def make_figure(acc, tconv, sconv, spec, evolution):
    u0, u_solver, u_exact, errs = acc
    steps, terr = tconv
    Ns, serr = sconv
    modes, lam_plot, measured = spec
    x, times, snaps, idx = evolution

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # (a) one case: solver vs exact answer key, plus the starting shape
    ax = axes[0, 0]
    ax.plot(x, u0[idx], color="gray", lw=1.5, label="start  u(x, 0)")
    ax.plot(x, u_exact[idx], "k-", lw=2.5, label="exact (Cole-Hopf)  u(x, 1)")
    ax.plot(x, u_solver[idx], "r--", lw=1.5, label="our solver  u(x, 1)")
    ax.set_title(f"(a) Solver matches exact answer key\n"
                 f"relative L2 error = {errs[idx]:.2e}")
    ax.set_xlabel("position x")
    ax.set_ylabel("u")
    ax.legend(fontsize=8)

    # (b) time-step convergence (log-log), with a 4th-order guide line
    ax = axes[0, 1]
    ax.loglog(steps, terr, "o-", label="solver error")
    guide = terr[0] * (steps[0] / steps) ** 4
    ax.loglog(steps, guide, "k:", label="ideal 4th-order")
    ax.set_title("(b) More time steps -> smaller error\n(RK4 ~ 4th order)")
    ax.set_xlabel("number of time steps")
    ax.set_ylabel("relative L2 error vs exact")
    ax.legend(fontsize=8)

    # (c) grid convergence
    ax = axes[1, 0]
    ax.semilogy(Ns, serr, "s-")
    ax.set_title("(c) Finer grid -> answer stops changing\n(modest grid is enough)")
    ax.set_xlabel("grid points N")
    ax.set_ylabel("relative L2 error vs finest grid")

    # (d) random-field spectrum: measured vs target
    ax = axes[1, 1]
    keep = modes <= 40
    ax.semilogy(modes[keep], lam_plot[keep], "k-", lw=2, label="target (FNO paper)")
    ax.semilogy(modes[keep], measured[keep], "r.", label="measured (our generator)")
    ax.set_title("(d) Random-field energy per frequency\nmatches the paper's recipe")
    ax.set_xlabel("frequency (mode number)")
    ax.set_ylabel("variance contribution")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "phase3_validation.png")
    fig.savefig(out, dpi=130)
    print(f"saved figure -> {os.path.normpath(out)}")


def main():
    print("=" * 70)
    print("Phase 3 solver validation")
    print("=" * 70)

    # Check 1
    acc = check_accuracy()
    u0, u_solver, u_exact, errs = acc
    print("\n[1] Accuracy vs exact Cole-Hopf answer key (N=256, 50 random cases):")
    print(f"    mean relative L2 error = {errs.mean():.3e}")
    print(f"    max  relative L2 error = {errs.max():.3e}")

    # Check 2
    tconv = check_time_convergence()
    steps, terr = tconv
    print("\n[2] Time-step convergence (N=256):")
    for s, e in zip(steps, terr):
        print(f"    {s:5d} steps -> error {e:.3e}")

    # Check 3
    sconv = check_space_convergence()
    Ns, serr = sconv
    print("\n[3] Grid convergence:")
    for n, e in zip(Ns, serr):
        print(f"    N={n:5d} -> error vs finest {e:.3e}")

    # Check 4
    spec = check_grf_spectrum()
    modes, lam_plot, measured = spec
    # compare measured vs target on the well-resolved low modes (1..20)
    band = (modes >= 1) & (modes <= 20)
    ratio = measured[band] / lam_plot[band]
    print("\n[4] Random-field spectrum (modes 1..20):")
    print(f"    mean measured/target ratio = {ratio.mean():.3f} "
          f"(1.00 = perfect)")
    print(f"    std of empirical std(u0)   = {u0.std():.3f}")

    # An evolution snapshot for the figure
    x = grid(256)
    rng = np.random.default_rng(7)
    u0e = sample_grf(256, 1, rng)
    _, times, snaps = solve_burgers(u0e, n_steps=2000, save_every=500)
    evolution = (x, times, snaps, 0)  # idx 0 used for case (a) too
    # reuse case 0 from accuracy check for panel (a)
    make_figure(acc, tconv, sconv, spec, (x, times, snaps, 0))

    # Save the raw numbers for the record
    summary = {
        "accuracy_mean_rel_l2": float(errs.mean()),
        "accuracy_max_rel_l2": float(errs.max()),
        "time_convergence": {int(s): float(e) for s, e in zip(steps, terr)},
        "space_convergence": {int(n): float(e) for n, e in zip(Ns, serr)},
        "grf_spectrum_ratio_modes_1_20": float(ratio.mean()),
        "grf_empirical_std": float(u0.std()),
    }
    out = os.path.join(HERE, "..", "data", "phase3_validation_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved numbers -> {os.path.normpath(out)}")
    print("\nDone.")


if __name__ == "__main__":
    main()
