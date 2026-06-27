# Quantizing a Fourier Neural Operator: an honest INT8 study on Burgers' equation

**Author:** Abdallah Faisal Ayoob · Student ID 23I-6058

This repository contains everything for a small, self-contained research project:
take a standard Fourier Neural Operator (FNO) — a machine-learning model that
solves a physics equation — shrink it to 8-bit integers (INT8), and measure
honestly what breaks, what doesn't, and why. The full write-up is in
[`paper/main.pdf`](paper/main.pdf).

**One-line result:** INT8 *weights* are free (even the complex Fourier weights),
but INT8 *activations* cost about 4× the error because the Fourier layers are
heavy-tailed; off-the-shelf INT8 export gives no benefit until the FFT is
rewritten as a matrix multiply, which then delivers a real 3.7× size cut.

Every number and figure in the paper is produced by a script here. Nothing is
typed in by hand or invented.

---

## What's in here

```
fno-quantization/
├── docs/
│   ├── related_work.md      # Phase 1: plain-language literature review
│   └── problem_setup.md     # Phase 2: Burgers' equation + the FNO, explained
├── src/
│   ├── burgers_solver.py    # ground-truth solver + exact Cole-Hopf check + random fields
│   ├── validate_solver.py   # proves the solver is correct (4 checks + figure)
│   ├── generate_data.py     # makes the train/val/test dataset
│   ├── fno.py               # the FNO model, from scratch
│   ├── utils.py             # relative-L2 loss, normalizer, data loading
│   ├── train_fno.py         # trains the FP32 model (one seed per run)
│   ├── benchmark.py         # FP32 size + latency + tuned-solver speed baseline
│   ├── eval_plots.py        # prediction-vs-truth figure
│   ├── quantize.py          # INT8/FP16 fake-quant, QAT wrapper (the study core)
│   ├── run_quant_study.py   # accuracy under every precision (3 seeds)
│   ├── train_qat.py         # quantization-aware training
│   ├── fno_onnx.py          # ONNX-exportable FNO (FFT rewritten as matrices)
│   ├── onnx_edge.py         # REAL ONNX Runtime latency + size (einsum vs matmul)
│   └── summary.py           # the final combined results table
├── paper/
│   ├── main.tex             # the paper (LaTeX)
│   └── main.pdf             # the compiled paper
├── figures/                 # all generated figures
├── data/                    # generated dataset (regenerable; see below)
├── models/                  # trained models + results JSON (regenerable)
├── references.bib           # verified references only
├── requirements.txt         # exact package versions
├── README.md                # this file
└── NOTES.md                 # decision log: why every choice was made
```

---

## Setup

Python 3.11. Install the exact versions used:

```bash
python3 -m pip install -r requirements.txt
# for the edge-deployment step only, also:
python3 -m pip install onnx onnxruntime
```

PyTorch is the CPU-only build — this project needs no GPU. All commands below are
run **from the project root** (`fno-quantization/`). Each script finds its own
data/figure folders, so the working directory does not matter as long as you run
them as shown.

---

## Reproduce every result, from scratch

Run these in order. Approximate times are for a normal CPU.

```bash
# 1. Make the ground-truth dataset (~80 s). Fixed seed -> identical data every time.
python3 src/generate_data.py

# 2. Prove the solver is correct (a few seconds). -> figures/phase3_validation.png
python3 src/validate_solver.py

# 3. Train the FP32 FNO, three seeds (~2 min each). -> models/fno_seed{0,1,2}.pt
python3 src/train_fno.py --seed 0 --epochs 100
python3 src/train_fno.py --seed 1 --epochs 100
python3 src/train_fno.py --seed 2 --epochs 100

# 4. FP32 size + latency, and the honest tuned-solver speed baseline (~30 s).
python3 src/benchmark.py

# 5. Prediction-vs-truth picture. -> figures/phase4_predictions.png
python3 src/eval_plots.py

# 6. The quantization accuracy study, 3 seeds (~1 min).
#    -> figures/phase5_accuracy_bars.png, phase5_bitwidth_sweep.png
python3 src/run_quant_study.py

# 7. Quantization-aware training, 3 seeds (~5 min). -> models/qat_results.json
python3 src/train_qat.py --epochs 40

# 8. REAL ONNX Runtime edge benchmark (~1 min). -> models/benchmark_onnx.json
python3 src/onnx_edge.py

# 9. The final combined results table. -> figures/phase5_summary_table.png
python3 src/summary.py
```

Then build the paper (it pulls figures from `figures/`):

- **Easiest:** upload `paper/main.tex` and the `figures/` folder to
  [Overleaf](https://www.overleaf.com) and click Recompile.
- **Local:** any LaTeX install — `cd paper && pdflatex main.tex` (run twice for
  references), or `tectonic main.tex`.

---

## What you should see (expected numbers)

These are the headline results (mean over 3 seeds). Small differences across
machines are normal; the *relative* story is what matters.

| Precision | test relative-L2 | vs FP32 |
|---|---|---|
| FP32 (reference) | 0.00085 | 1.0× |
| FP16 | 0.00086 | 1.0× (free) |
| INT8 weights only | 0.00111 | 1.3× (nearly free) |
| INT8 full PTQ | 0.00346 | 4.1× |
| INT8 + QAT | 0.00327 | 3.9× (barely helps) |
| INT8 per-channel acts | 0.00199 | 2.3× |

Real ONNX Runtime (1 CPU thread): FP32 matmul **0.78 ms / 2.28 MB**; INT8 matmul
**1.15 ms / 0.61 MB** (3.7× smaller). Off-the-shelf INT8 (einsum) gives no gain.

The FP32 accuracy (0.00085) matches the original FNO paper's GELU Burgers result
(~0.0007), confirming the model and data are trustworthy.

---

## Notes

- **Data and models are regenerable** and are not required to be kept; steps 1
  and 3 recreate them exactly from fixed seeds.
- **Hardware:** all timings here are on a CPU. INT8 *speed-ups* need hardware with
  fast integer units (e.g. an "AI PC" laptop's NPU); see the paper's limitations.
- **Why some commands take a `--seed`:** the project reports mean ± standard
  deviation over 3 seeds, never a single lucky run.
- For *why* each choice was made (and how to defend it), read
  [`NOTES.md`](NOTES.md).
