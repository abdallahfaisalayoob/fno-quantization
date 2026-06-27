# NOTES — every decision, and why

This is the project's logbook, written so I (Abdallah) can read it once and
defend any part of the work — code, maths, or results — without notes, including
in a live viva. Plain language. Every technical term is defined where it first
matters.

---

## 1. The contribution, stated honestly

The original idea was "nobody has quantized an FNO." That turned out to be
**false**, and I corrected course early. van den Dool et al. (2023) already
quantized an FNO — but with quantization-aware training, and they reported only
*FLOPs* (a theoretical count of arithmetic operations), never real hardware cost,
and never looked at the FFT. The 2024 ICLR "mixed precision" paper that says low
precision was "not studied" for FNO is about **16-bit floating-point training**
(to save GPU memory), not **8-bit integer inference**.

So my honest, defensible contribution is the narrower, genuinely-unmeasured one:
**the real-hardware INT8 inference story for an FNO** — measured accuracy, size,
and latency — plus a focused look at what INT8 does to the FFT-based Fourier
layer. If asked "what's new?", I say exactly that, and I do **not** claim to be
first to quantize an FNO.

---

## 2. Burgers' equation and the data (Phases 2–3)

- **Why Burgers:** it is the simplest PDE that still behaves like a real fluid
  (a nonlinear self-carrying term plus viscosity). It is 1D so data is cheap, it
  is the standard FNO benchmark, and it has an exact reference solution to check
  against. The novelty is the quantization, not the physics — so I kept the
  physics standard on purpose.

- **Exact setup (verified against the FNO paper, not from memory):** viscosity
  ν = 0.1, domain (0,1) with periodic boundaries (the line wraps into a loop),
  map the starting shape u(x,0) to the shape one second later u(x,1). Starting
  shapes are random smooth periodic curves from the Gaussian random field
  𝒩(0, 625(−Δ+25I)⁻²). I generate them mean-zero (matching the reference code).

- **Why I wrote my own solver instead of downloading PDEBench:** I can explain
  every line in a viva, and for periodic boundaries the FFT-based (pseudo-
  spectral) method is the natural, standard, very accurate choice. The solver
  uses an *integrating-factor Runge–Kutta* time step: the stiff diffusion part
  has an exact solution in the frequency domain (each frequency decays by a fixed
  factor), so I factor that out exactly and only do numerical work on the harder
  nonlinear part.

- **How I know the data is correct:** Burgers' equation has an exact analytical
  trick — the **Cole–Hopf transformation** — that turns it into the simple heat
  equation, which I can solve exactly. My solver agrees with this exact answer to
  about **7×10⁻¹⁰** relative error. That is my "answer key."

- **A mistake I caught (worth telling the examiner):** my first grid-convergence
  check reported a fake 0.67% error at 256 points. It contradicted the physics
  (the t=1 solution is extremely smooth), so I investigated and found the bug was
  in my *check*, not the solver — I had down-sampled by taking every k-th point,
  which causes "aliasing" (high frequencies folding onto low ones). Switching to
  proper spectral down-sampling fixed it; convergence is then clean to ~10⁻¹². The
  lesson: when a number disagrees with the physics, suspect the measurement.

- **The damping surprise:** at ν = 0.1 over a full second, the solution is damped
  to about 1.5% of the input's amplitude. I checked this is *not* a bug — it is
  exactly the standard FNO Burgers benchmark (same field, same ν, same split-step
  solver). Because the solution is small, I use the **relative L2 error** (the
  mistake divided by the size of the true answer), which is scale-invariant — so
  the small amplitude does not matter. This is the same metric the paper reports.

- **Resolution and size:** 256 grid points (the solution is so smooth that 256
  resolves it to ~10⁻¹²), 1000 train / 100 val / 200 test pairs, one fixed seed.
  A few thousand pairs is plenty; over-generating just wastes time.

---

## 3. The FNO model (Phase 4)

- **From scratch in PyTorch**, not a library, so I can defend every line. Three
  parts: *lift* (turn 1 number per point into 64 channels), four *Fourier layers*,
  *project* (back to 1 number). Each Fourier layer = a frequency path (FFT → keep
  the lowest 16 frequencies → multiply by learned complex weights → inverse FFT)
  plus a local per-point linear path, added, then a smooth nonlinearity (GELU).

- **Size matched to the paper** (4 layers, width 64, 16 modes → 549,569
  parameters) so I can check my accuracy against their published number, and
  because that size is already small and edge-appropriate.

- **Training:** relative-L2 loss (the paper's loss; scale-invariant so it copes
  with the small targets), Adam, cosine learning-rate decay, input/output
  normalization to ~unit scale. Normalizing also helps INT8 later: the model then
  works with O(1) numbers instead of O(0.01), which quantizes better.

- **The corrected target number (important):** an early draft said the paper's
  Burgers error was ~0.015. That was a misread of the paper's table. The real
  number is **0.0018** (ReLU) / **0.0007** (GELU). My GELU model reaches
  **0.00085**, which *matches* the paper — a genuine reproduction, not an
  implausible improvement. I checked this before trusting it.

- **The honest speed result (McGreivy & Hakim discipline):** I did not compare
  the FNO against a deliberately-slow solver. Tuned to the *same accuracy* as the
  FNO, the classical solver needs only ~10 time steps and runs in ~1.2 ms —
  *faster* than the FNO's ~1.9 ms on the same CPU. A naive comparison against an
  over-resolved 2000-step solver (233 ms) would have claimed a fake ~120×
  speed-up. So on this small problem the FNO has **no speed advantage**; the real
  story is how far it can be **compressed**. Stating this protects the paper's
  credibility.

---

## 4. The quantization study (Phase 5)

- **Why "fake quantization":** real tools (PyTorch INT8, ONNX) refuse to quantize
  the FFT and the complex Fourier weights. To study exactly those, I round a
  tensor onto INT8 (or FP16) and back, computing in FP32. This produces the exact
  numbers a real INT8 model would compute, so the accuracy is faithful, while
  letting me switch quantization on/off for any part. INT8 here means: map values
  to 256 integers using a *scale* set by the largest value.

- **A correctness fix that changed the headline (tell the examiner):** activation
  scales must be computed **per sample**, because an edge device handles one input
  at a time. My first version computed one scale across the whole batch — so one
  outlier sample coarsened everyone, and the batch size leaked into the result. It
  reported INT8 costing ~18×. Fixing it to per-sample gave the true ~4×. Same
  lesson as before: a subtle measurement choice can dominate the answer.

- **Findings, with the mechanism:**
  - **INT8 weights are nearly free (1.3×)**, *including* the complex spectral
    weights — the opposite of my initial guess that they'd be fragile.
  - **INT8 activations are the cost (~4×).** Why: the Fourier-layer activations
    are *heavy-tailed* — their largest value is 10–13× their standard deviation.
    INT8's single scale is set by that outlier, leaving ordinary values with few
    effective levels, so they round poorly.
  - **Two checks confirm the mechanism:** (a) giving each channel its own scale
    (per-channel activations) cuts 4.1× → 2.3×, i.e. fixing the outlier problem
    helps; (b) the activation bit-width sweep is smooth — 8-bit is the first
    painful point, ~12-bit is near-lossless.
  - **The FFT's role:** it can never run in INT8 (no runtime has an 8-bit FFT), so
    it stays float; and being a global operation, it spreads any one activation's
    rounding error across the whole signal. Quantizing the inverse-FFT output
    specifically adds a small extra penalty.

- **Why QAT barely helps (and aggressive QAT hurts):** quantization-aware
  training fine-tunes the weights to tolerate INT8 (using the "straight-through"
  trick so gradients flow past the rounding). It recovers only ~1.1× here, and a
  high-learning-rate version actually made things *worse* (it knocked the
  well-trained weights out of their good basin). The reason is principled: the
  loss is **information lost in the activations**, which adjusting *weights*
  cannot recover. This is unlike typical CNNs, where QAT recovers most of the
  loss — a genuinely interesting negative result. Note: per-channel activation
  scaling (a range fix) beats QAT (a weight fix), which confirms the diagnosis.

- **3-seed protocol:** the dataset is fixed (one task); the 3 seeds vary the model
  training. Every reported number is mean ± standard deviation over the 3 seeds.

---

## 5. Real edge deployment, and the matmul recipe (Phase 5)

- **Why a plain ONNX export fails:** the FNO uses the FFT and complex-valued
  weights, which ONNX export cannot handle. I confirmed this — it errors on the
  complex weights.

- **The fix (and it's exact, not an approximation):** the Fourier layer only
  keeps the lowest 16 frequencies. "Do an FFT, then keep only 16 frequencies" is
  the same as multiplying by a fixed 16×256 matrix (the lowest 16 rows of the
  Discrete Fourier Transform); the inverse step is another fixed matrix. So I
  replace the FFT with two fixed real matrices. This computes the *identical*
  function (verified to ~10⁻⁸) using only real matrix multiplies, which ONNX
  exports and can quantize.

- **The deployment finding (measured on a real CPU through ONNX Runtime):**
  - **Off-the-shelf INT8 helps the FNO not at all.** With the natural `einsum`
    formulation, the spectral path exports as `Einsum` operations that the
    quantizer ignores, so the ~2 MB of spectral weights stay float and the added
    quantize/dequantize overhead makes the model *slower*. I confirmed this by
    inspecting the ONNX graph (32 Einsum ops left unquantized).
  - **The matmul recipe unlocks it:** rewritten as `MatMul`, the quantizer engages
    the spectral weights, giving a real **3.7× size reduction** (2.28 → 0.61 MB).
    Bonus: the matmul form is **2× faster than einsum even in FP32**.
  - **INT8 still doesn't speed up latency on CPU** because dynamic-quantization
    overhead outweighs INT8's benefit on so small a model. Real INT8 *speed* needs
    hardware with fast integer units — an NPU. I state this as an open limitation
    rather than guessing.

---

## 6. Honesty and reproducibility rules I followed

- **No fabricated numbers.** Every value in the paper comes from a script that
  actually ran. If something looked too good or too bad, I investigated before
  trusting it (I caught two measurement bugs this way).
- **No fabricated citations.** Every reference was checked against the real paper
  by web search before being added to `references.bib`. The "mixed precision not
  studied" quote and the 0.0018 Burgers number were both verified directly.
- **Weak-baseline discipline** (McGreivy & Hakim): always compare against a
  *properly tuned* classical solver and the FP32 model; fix seeds; report mean ±
  std over ≥3 runs.
- **Hardware honesty:** all timings are on a cloud CPU; the NPU speed question is
  left explicitly open. The controlled-study accuracy uses fake quantization
  (faithful to INT8 arithmetic, computed in FP32); the ONNX numbers are real.

---

## 7. The shortest version (if asked to summarise in 30 seconds)

I trained a small Fourier Neural Operator on Burgers' equation and measured what
8-bit quantization does to it on real hardware. The weights compress for free,
but the activations don't: the Fourier layers make a few big outliers that 8-bit
rounding handles badly, so accuracy drops about 4×, and retraining can't fix it
because the information is lost in the activations, not the weights. Standard
INT8 export gives no benefit because the FFT stays in floating point — but
rewriting the FFT as a matrix multiply makes the model genuinely compressible,
3.7× smaller. On this small problem a tuned classical solver is already as fast,
so the honest conclusion is about compressibility, not speed.
