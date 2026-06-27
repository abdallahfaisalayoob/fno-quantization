# Related Work — Phase 1 Literature Check

This file summarizes the papers that matter for this project, in plain language.
Every technical term is defined the first time it appears. Each summary is based
on the actual paper (checked by web search and by reading the abstract or full
text), not on memory. Real links are given for everything.

**Quick definitions used throughout this file:**

- **PDE (partial differential equation):** a math equation that describes how
  something (like a fluid) changes over space and time. Solving it tells you,
  for example, what a wave looks like one second from now.
- **Numerical solver:** the classical, non-machine-learning way to solve a PDE.
  It chops space and time into a grid and steps forward. It is accurate but can
  be slow.
- **Neural operator:** a machine-learning model that learns to map one function
  to another. Here: from "the starting state of the fluid" to "the state of the
  fluid later." Once trained, it is fast.
- **FNO (Fourier Neural Operator):** a specific neural operator. Its key trick:
  it does part of its math in the **frequency domain**. It uses the **FFT (Fast
  Fourier Transform)** to turn the data into a sum of waves, multiplies the
  low-frequency waves by learned weights, then uses the **inverse FFT** to turn
  it back. This is what makes it good at PDEs.
- **Quantization:** storing and computing with numbers using fewer bits. Normal
  models use **FP32** (32-bit floating point). Quantization shrinks this to, for
  example, **FP16** (16-bit float) or **INT8** (8-bit integer). Fewer bits means
  smaller files and often faster math, but possibly some lost accuracy.
- **PTQ (post-training quantization):** quantize a model *after* it is fully
  trained. Quick and easy. No retraining.
- **QAT (quantization-aware training):** simulate the quantization error *during*
  training so the model learns to cope with it. More work, usually more accurate.

---

## 1. The original FNO paper (Li et al., 2020 / ICLR 2021)

**Title:** "Fourier Neural Operator for Parametric Partial Differential Equations"
**Authors:** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu,
Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar.
**Link:** https://arxiv.org/abs/2010.08895

This is the paper that introduced the FNO. Its main idea is to learn the math
that solves a whole family of PDEs at once, instead of solving one case at a
time like a classical solver does. It does this by learning weights in the
frequency domain (after an FFT), which is both expressive and efficient. The
authors test it on three standard problems — Burgers' equation, Darcy flow, and
Navier-Stokes — and report that, once trained, the FNO is up to roughly three
orders of magnitude (about 1000x) faster than a classical solver, while staying
accurate. We use this paper for two things: the FNO design we will build, and
the Burgers' equation accuracy numbers we will try to reproduce as a sanity
check in Phase 4.

---

## 2. Mixed-precision neural operators (Tu, White, et al., ICLR 2024)

**Title:** "Guaranteed Approximation Bounds for Mixed-Precision Neural Operators"
**Authors:** Renbo Tu, Colin White, Jean Kossaifi, Boris Bonev, Nikola Kovachki,
Gennady Pekhimenko, Kamyar Azizzadenesheli, Anima Anandkumar.
**Link:** https://arxiv.org/abs/2307.15034

This is the paper the project prompt points to as the source of the "this hasn't
been studied" gap. I read it carefully to check exactly what it does and does
not cover. It is about **training** an FNO faster and with less memory by using
**half precision** — the floating-point formats **FP16** and **bf16** (a 16-bit
float). It proves that if you reduce precision in a careful, targeted way, the
FNO's answer stays close to the full-precision answer. It reports savings in GPU
memory (up to ~50%) and training speed (up to ~58%) on training GPUs.

**The key sentence I verified (their own words, Section 2):**
> "While well-studied for standard neural nets, mixed-precision training has not
> been studied for FNO."

**What this means for our novelty, stated honestly:** their gap is about
*floating-point training* (FP16 / bf16). It is **not** about **INT8** (8-bit
*integer*) and it is **not** about **inference** (using the trained model) on
real hardware. The paper does not study INT8 at all (it only briefly *simulates*
FP8 by clipping). So the prompt's distinction is correct and still holds: this
paper covers FP16/bf16 *training*, leaving INT8 *inference* open. We can lean on
this — but only for that narrow, accurate claim.

---

## 3. Closest prior work — quantized neural PDE solvers (van den Dool et al., 2023)

**Title:** "Efficient Neural PDE-Solvers using Quantization Aware Training"
**Authors:** Winfried van den Dool, Tijmen Blankevoort, Max Welling, Yuki M. Asano.
**Venue:** ICCV 2023 Workshop (Resource Efficient Deep Learning for Computer Vision).
**Link:** https://arxiv.org/abs/2308.07350

This is the most important paper for us to be honest about, because it is the
closest existing work. I checked exactly what it did.

- **It DID quantize an FNO.** The three architectures it tests are the **FNO**,
  a **UNet** (a common convolutional network), and a **Transformer**. So the
  statement "nobody has ever quantized an FNO" is **false**, and we must not make
  it. (See the honest-novelty note at the bottom.)
- **It used QAT** (quantization-aware training) on weights and activations, down
  to low bit-widths, across four standard PDE datasets.
- **What it measured for efficiency:** **FLOPs** — "floating-point operations,"
  a *theoretical count* of how much math the model does. The abstract spans
  "three orders of FLOPs magnitudes." FLOPs is a paper-and-pencil estimate of
  cost.
- **What it did NOT measure:** real **wall-clock latency** (actual seconds taken)
  on real hardware, and it did **not** deploy to any real edge device or
  microcontroller. FLOPs and real latency are not the same thing — a model can
  have fewer FLOPs but run slower in practice, depending on the hardware and how
  well the operations are supported.

This paper is the reason we must sharpen our novelty claim (see bottom).

---

## 4. Background: PTQ vs QAT, and what INT8 actually is

For a clear, well-cited explainer of the two quantization styles and of INT8
integer-arithmetic inference, I use two real, foundational references:

**(a) Survey:** Gholami, Kim, Dong, Yao, Mahoney, Keutzer (2021), "A Survey of
Quantization Methods for Efficient Neural Network Inference."
**Link:** https://arxiv.org/abs/2103.13630
This is the standard, heavily-cited overview. It defines quantization (mapping
continuous real numbers onto a small fixed set of integers), and explains the
trade-off: fewer bits → smaller and often faster model, at the risk of some
accuracy loss. It lays out PTQ vs QAT cleanly.

**(b) The INT8 method itself:** Jacob, Kligys, Chen, Zhu, Tang, Howard, Adam,
Kalenichenko (2018), "Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference," CVPR 2018.
**Link:** https://arxiv.org/abs/1712.05877
This is the paper behind the standard INT8 scheme used in TensorFlow Lite and,
in spirit, in PyTorch/ONNX. It shows how to do inference using only 8-bit integer
arithmetic, and includes a training procedure (this is the origin of QAT).

**Plain-language summary of the difference (the part I will use in the paper):**
PTQ takes a finished FP32 model and squeezes its numbers down to INT8 using a
small "calibration" set to pick the scaling, with no retraining — fast, but it
can lose accuracy on sensitive models. QAT instead pretends to quantize *during*
training, so the model learns to tolerate the rounding, usually recovering most
of the lost accuracy at the cost of a retraining run.

---

## 5. Honest-benchmarking discipline (McGreivy & Hakim, Nature MI 2024)

**Title:** "Weak baselines and reporting biases lead to overoptimism in machine
learning for fluid-related partial differential equations"
**Authors:** Nick McGreivy, Ammar Hakim.
**Venue:** Nature Machine Intelligence, 2024.
**Link:** https://www.nature.com/articles/s42256-024-00897-5

This is a warning paper, and the project prompt requires us to follow its
discipline. The authors reviewed the machine-learning-for-PDE literature and
found that **79% (60 of 76)** of papers claiming to beat a classical numerical
method compared against a **weak baseline** — a numerical solver that was not
tuned to be fast or fair. They also found widespread **reporting bias** (good
results get published, negative or "it didn't work" results get buried). The
takeaway for us: every speed-up claim we make must be against a properly-tuned
classical solver **and** against the full-precision (FP32) FNO at *matched
accuracy*, with fixed random seeds and results averaged over at least 3 runs
(reporting mean ± standard deviation, never a single lucky run). If INT8 makes
things worse, we report that plainly.

---

## 6. Fresh novelty check — has anyone already done *our exact* study?

The prompt asks for a fresh search to confirm nobody has already published this
specific INT8-FNO-inference study. I searched for: "INT8 Fourier Neural Operator,"
"quantized FNO," "FNO microcontroller," "FNO edge deployment," "quantized neural
operator 8-bit inference 2025," and "FNO FFT low-precision frequency sensitivity."

**What exists (and is close):**
- **van den Dool et al. 2023** (above): quantized an FNO with **QAT**, measured
  **FLOPs**, no real-hardware latency, no edge device. *Closest prior work.*
- **Tu/White et al. 2024** (above): FP16/bf16 **training** of FNO, not INT8, not
  inference latency.
- One **photonic-hardware** paper mentions running an FNO-style Fourier layer at
  5-bit precision on a special optical chip — this is custom analog hardware, not
  standard software INT8 on a normal CPU, so it does not overlap with us.
- A newer 2025 paper by the same first author, **"Adaptive Mesh-Quantization for
  Neural PDE Solvers"** (https://arxiv.org/abs/2511.18474), targets **graph
  neural networks** (MP-PDE, GraphViT) on irregular meshes, reports **FLOPs**,
  and does **not** touch FNO, Burgers' equation, or real CPU latency. No overlap.

**What does NOT exist (verified by these searches):** a study that takes a small
FNO and reports, on real hardware, the **INT8 post-training quantization** story
for **inference** — actual measured **wall-clock latency**, **model size**, and
**accuracy** — and that specifically dissects **what INT8 does to the FFT /
inverse-FFT step inside the Fourier layer**, all under McGreivy-style honest
baselines. I found no paper doing this.

### Honest novelty statement (this is what we can defend)

We **cannot** claim "nobody has ever quantized an FNO" — van den Dool et al. did,
with QAT, in 2023. We **can** honestly claim the following narrower contribution,
which the searches show is genuinely open:

1. **Real measured hardware latency**, not FLOPs — actual seconds on a real
   "AI PC" laptop (an Intel Core Ultra 7 258V "Lunar Lake" machine: ordinary CPU
   cores plus an on-chip NPU, a Neural Processing Unit built for efficient 8-bit
   inference), plus model-size-on-disk, for a quantized FNO. Prior work reported
   only the theoretical FLOPs count. (Heavy training runs in this repo are done
   on a plain CPU in the cloud; the final latency numbers come from the laptop.)
2. **INT8 post-training quantization (PTQ)** specifically, as the cheap deployment
   path, with QAT used only as a recovery step if PTQ degrades accuracy. Prior
   FNO work used QAT only.
3. **A focused measurement of how INT8 affects the FFT/inverse-FFT spectral
   layer** — the part of the FNO most likely to be sensitive. Nobody has isolated
   and reported this.
4. **An edge-deployment proxy** via ONNX Runtime on a CPU-only execution provider,
   benchmarked honestly as a stand-in for a constrained device.

This is a small but real and previously-unmeasured contribution. It fits the
project's goal: a clearly new measurement, honestly reported.

---

## Open question for the supervisor (you) before Phase 2

Because van den Dool already quantized an FNO (with QAT, in FLOPs), our headline
shifts from "first to quantize an FNO" to "first to report **real-hardware INT8
inference cost and FFT-layer sensitivity** for an FNO, under honest baselines."
I think this is still a solid, defensible undergrad contribution — but it is your
call. The bottom of this file states exactly what we can and cannot claim so you
can decide before any code is written.

---

## Sources

- Li et al., FNO: https://arxiv.org/abs/2010.08895
- Tu, White et al., Mixed-Precision Neural Operators (ICLR 2024): https://arxiv.org/abs/2307.15034
- van den Dool et al., Quantization-Aware Training for Neural PDE Solvers (ICCVW 2023): https://arxiv.org/abs/2308.07350
- van den Dool et al., Adaptive Mesh-Quantization (2025, graph nets, no overlap): https://arxiv.org/abs/2511.18474
- Gholami et al., Survey of Quantization Methods: https://arxiv.org/abs/2103.13630
- Jacob et al., Integer-Arithmetic-Only Inference (CVPR 2018): https://arxiv.org/abs/1712.05877
- McGreivy & Hakim, Weak baselines (Nature Machine Intelligence 2024): https://www.nature.com/articles/s42256-024-00897-5
