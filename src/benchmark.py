"""
benchmark.py
============

Measure the practical cost of a trained FNO: how long one prediction takes
(latency) and how big the model is on disk (size). Phase 5 will reuse this to
compare the quantized versions against this FP32 baseline.

We follow honest-benchmarking practice:
  - warm up first (the first few runs are always slower and unrepresentative),
  - time many runs and report mean +/- standard deviation,
  - measure single-sample (batch = 1) latency, which is the realistic case for an
    edge device responding to one input at a time,
  - report both default-threads and single-thread CPU latency, since an edge
    device may only give the model one core.

NOTE ON HARDWARE: these numbers are measured on the cloud CPU this repo runs on.
The final paper numbers should be taken on the target laptop (Intel Core Ultra 7
258V). This script runs unchanged there; just run it on the laptop.

Usage:
  python3 src/benchmark.py
"""

import json
import os
import time

import numpy as np
import torch

from fno import FNO1d, count_parameters
from utils import load_split
from burgers_solver import sample_grf, solve_burgers, cole_hopf_exact

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
MODEL_DIR = os.path.join(HERE, "..", "models")


def time_latency(model, x, n_warmup=10, n_runs=100):
    """Return mean and std of single-prediction latency in milliseconds."""
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000.0)  # ms
    return float(np.mean(times)), float(np.std(times))


def model_size_mb(model):
    """Size on disk of just the model weights, in megabytes."""
    tmp = os.path.join(MODEL_DIR, "_tmp_size.pt")
    torch.save(model.state_dict(), tmp)
    mb = os.path.getsize(tmp) / 1e6
    os.remove(tmp)
    return mb


def solver_baseline(target_acc=8e-4):
    """
    Time the classical solver as a FAIR speed baseline (McGreivy & Hakim
    discipline): find the smallest number of time steps that still reaches the
    FNO's accuracy, and time the solver there. Comparing the FNO against an
    over-resolved (needlessly accurate, slow) solver would be a weak baseline and
    would exaggerate any speed-up.

    Returns a dict with the tuned baseline and, for contrast, the over-resolved
    one, so the paper can show both honestly.
    """
    rng = np.random.default_rng(123)
    u0 = sample_grf(256, 1, rng)
    exact = cole_hopf_exact(u0, nu=0.1, t_final=1.0)

    def acc_and_time(n_steps):
        u = solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=n_steps)
        err = float(np.linalg.norm(u - exact) / np.linalg.norm(exact))
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=n_steps)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return err, float(np.median(ts))

    # smallest step count that still beats target accuracy
    tuned_steps, tuned_err, tuned_ms = None, None, None
    for ns in [5, 8, 10, 12, 15, 20, 30, 50]:
        err, ms = acc_and_time(ns)
        if err <= target_acc:
            tuned_steps, tuned_err, tuned_ms = ns, err, ms
            break
    over_err, over_ms = acc_and_time(2000)  # the over-resolved (unfair) baseline

    print(f"[classical solver] tuned to FNO accuracy: {tuned_steps} steps -> "
          f"err {tuned_err:.1e}, {tuned_ms:.2f} ms/solve   |   "
          f"over-resolved: 2000 steps -> err {over_err:.1e}, {over_ms:.1f} ms")
    return {
        "target_accuracy": target_acc,
        "tuned_steps": tuned_steps, "tuned_accuracy": tuned_err,
        "tuned_ms_per_solve": tuned_ms,
        "overresolved_steps": 2000, "overresolved_accuracy": over_err,
        "overresolved_ms_per_solve": over_ms,
    }


def load_model(seed):
    ckpt = torch.load(os.path.join(MODEL_DIR, f"fno_seed{seed}.pt"),
                      weights_only=False)
    model = FNO1d(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main():
    # One real test input, shaped (1, N, 1) for a single prediction.
    u0_te, _ = load_split(DATA_DIR, "test")
    x = u0_te[:1]

    results = []
    for seed in [0, 1, 2]:
        path = os.path.join(MODEL_DIR, f"fno_seed{seed}.pt")
        if not os.path.exists(path):
            continue
        model = load_model(seed)

        # default threads
        torch.set_num_threads(torch.get_num_threads())
        n_threads = torch.get_num_threads()
        lat_mean, lat_std = time_latency(model, x)

        # single thread (a "one core" edge scenario)
        torch.set_num_threads(1)
        lat1_mean, lat1_std = time_latency(model, x)
        torch.set_num_threads(n_threads)  # restore

        size = model_size_mb(model)
        n_params = count_parameters(model)

        print(f"[seed {seed}] FP32  params={n_params:,}  size={size:.2f} MB  "
              f"latency({n_threads}thr)={lat_mean:.2f}+/-{lat_std:.2f} ms  "
              f"latency(1thr)={lat1_mean:.2f}+/-{lat1_std:.2f} ms")

        results.append({
            "seed": seed, "precision": "fp32", "n_params": n_params,
            "size_mb": size, "n_threads": n_threads,
            "latency_ms_mean": lat_mean, "latency_ms_std": lat_std,
            "latency_1thread_ms_mean": lat1_mean, "latency_1thread_ms_std": lat1_std,
        })

    # Fair classical-solver baseline for context (the honest speed comparison)
    print()
    solver = solver_baseline(target_acc=8e-4)

    if results:
        lats = [r["latency_ms_mean"] for r in results]
        fno_ms = float(np.mean(lats))
        print(f"\nFP32 baseline summary: size={results[0]['size_mb']:.2f} MB, "
              f"FNO latency = {fno_ms:.2f} +/- {np.std(lats):.2f} ms "
              f"(mean over seeds, {results[0]['n_threads']} threads)")
        print(f"Honest speed context: FNO {fno_ms:.2f} ms vs tuned solver "
              f"{solver['tuned_ms_per_solve']:.2f} ms "
              f"-> FNO is {solver['tuned_ms_per_solve']/fno_ms:.2f}x the "
              f"solver's speed (a well-tuned solver is competitive here).")
        out = os.path.join(MODEL_DIR, "benchmark_fp32.json")
        with open(out, "w") as f:
            json.dump({"fno": results, "classical_solver": solver}, f, indent=2)
        print(f"saved -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
