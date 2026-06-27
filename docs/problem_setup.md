# Problem Setup — Phase 2

This file explains, in plain language, the exact problem the model will learn and
the model we will use. Every technical term is defined the first time it appears.
Short sentences on purpose. You should be able to read this once and explain it.

All the specific numbers below (viscosity, target time, initial-condition
distribution, model size, accuracy) are the values from the original FNO paper
(Li et al., 2021, arXiv:2010.08895), which I verified by reading the paper's
Burgers' section directly. We copy that setup on purpose, so that in Phase 4 we
can check our model against their published number. Nothing here is invented.

---

## 1. The job, in one sentence

We will train a model to look at the **starting shape** of a 1D fluid and
predict its **shape one second later**, without running a slow physics simulation.

---

## 2. What is Burgers' equation, and why is it the standard benchmark?

A **PDE (partial differential equation)** is a rule that says how something
changes over space and time. **Burgers' equation** is one of the simplest PDEs
that still behaves like a real fluid. It describes a quantity `u(x, t)` — think
of it as the speed of a fluid at position `x` and time `t` — moving along a 1D
line. Two things happen at once in Burgers' equation: the fluid **carries itself
along** (fast parts run into slow parts and can pile up into a sharp step, called
a *shock*), and the fluid **smooths itself out** (a stickiness called *viscosity*
spreads sharp features back out). The first effect is *nonlinear*, meaning the
output is not just proportional to the input — this is what makes the equation
interesting and hard. The second effect keeps the solution from becoming truly
discontinuous.

Burgers' equation is **the standard toy benchmark** in this field for three
plain reasons. First, it is 1D, so generating ground-truth data is cheap and
fast. Second, it is well understood — it has been studied for decades and there
are known reference solutions to check against. Third, and most importantly, it
contains the one ingredient that makes fluid PDEs hard (the self-carrying
nonlinear term) while staying small enough to experiment on quickly. The
original FNO paper and the widely-used PDEBench benchmark both use it. So using
it makes our results directly comparable to published work, which matters for the
honest-benchmarking discipline from Phase 1.

---

## 3. The exact setup (the verified FNO-paper configuration)

### The equation

We use the **1D viscous Burgers' equation** exactly as written in the FNO paper:

```
∂u/∂t  +  ∂/∂x ( u² / 2 )  =  ν · ∂²u/∂x²
```

In plain words, term by term:

- `∂u/∂t` — how fast the fluid speed changes in time. This is what we want to
  follow.
- `∂/∂x ( u² / 2 )` — the **self-carrying (nonlinear advection)** term. It is just
  a tidy way of writing `u · ∂u/∂x`: the fluid moves itself, and faster parts
  catch up to slower parts. This is the hard part.
- `ν · ∂²u/∂x²` — the **viscosity (diffusion)** term. `ν` (the Greek letter "nu")
  is the stickiness. It smooths out sharp features. A bigger `ν` means a smoother,
  easier problem.

### The fixed choices (from the paper, verified)

| Setting | Value | Plain meaning |
|---|---|---|
| Space | `x` in the interval `(0, 1)` | the fluid lives on a line of length 1 |
| **Boundary condition** | **periodic** | the line wraps into a loop: the right end connects back to the left end, so nothing leaks out |
| **Viscosity** `ν` | **0.1** | a fixed, moderate stickiness |
| Time | `t` from 0 to 1 | we simulate one second |
| **Target time** | **t = 1** | we predict the state at exactly one second |

### What the model reads in, and what it predicts out

- **Input:** the **initial condition** `u(x, 0)` — the starting shape of the fluid
  at time 0, given as its value at each point along the line.
- **Output:** the **solution** `u(x, 1)` — the shape of the fluid at time 1.

So the model learns a single mapping: *starting shape → shape one second later*.
It does **not** step through time; it jumps straight from start to finish in one
shot. This is the whole point of a neural operator — it replaces a slow
step-by-step simulation with one fast prediction.

### Where the starting shapes come from (the random initial conditions)

We do not train on one fluid. We train on **many random starting shapes** so the
model learns the general rule, not one example. The FNO paper draws each starting
shape `u(x, 0)` from a **Gaussian random field** — a recipe for generating
random, smooth, periodic wiggly curves. The paper writes this recipe as:

```
u₀  ~  μ = 𝒩( 0 , 625 · (−Δ + 25·I)⁻² )
```

You do **not** need the heavy math to defend this. In plain words: it is a random
curve generator, tuned so that the curves come out **smooth and wavy rather than
jagged**. The `(−Δ + 25·I)⁻²` part is what suppresses sharp high-frequency noise
(so you get gentle waves, not static), and the `625` sets how tall the waves are.
Each draw is a different smooth, periodic starting shape. We will implement this
exact generator in Phase 3 and show example curves so the recipe is concrete.

### Resolution and dataset size (the paper's standard)

- **Spatial resolution:** the line is sampled at evenly spaced points. The paper
  tested 256, 512, 1024, 2048, 4096, and 8192 points. For our study we only need
  **one modest resolution** (likely 256 or 1024 — finalized in Phase 3), because
  our contribution is about quantization, not about resolution.
- **Dataset size:** the paper used about **1000 training** and **200 test**
  examples. A few thousand pairs total is plenty, matching the project's "don't
  over-generate" rule. We finalize the exact count in Phase 3.

---

## 4. The model — a small Fourier Neural Operator (FNO)

We use a **small FNO**. "Small" is deliberate: a small model trains fast, and a
small model is the realistic target for the quantization-and-edge story that is
our actual contribution. We will use the **same size as the original paper**
(4 Fourier layers, width 64, 16 kept frequencies), because that size is already
small (~0.5 million numbers) and lets us check our accuracy against their
published result in Phase 4.

Here is what an FNO is, piece by piece. All three pieces are simple.

**(a) Lifting layer.** The input is just one number per point (the fluid speed
there). The lifting layer is a tiny per-point function that expands this one
number into a **width** of many numbers (here 64). Think of it as giving the
model more "scratch space" — more channels of information to work with at each
point. ("Width" = how many channels/features the model carries internally.)

**(b) Fourier layers — the heart of the FNO.** We stack **4** of these. Each
Fourier layer does two things in parallel and adds the results:

  1. **The frequency path.** It applies the **FFT (Fast Fourier Transform)** —
     a standard, exact operation that rewrites the curve as a sum of waves of
     different frequencies. It then **keeps only the lowest 16 frequencies**
     (the slow, large-scale waves) and throws away the rest. It multiplies those
     kept frequencies by **learned weights**, then applies the **inverse FFT** to
     turn the result back into a normal curve. Keeping only low frequencies is
     why the FNO is efficient and why it generalizes across resolutions: the big,
     slow features of a fluid matter most, and there are only a few of them.
     *(This frequency path is exactly the part our Phase 5 study will push to
     INT8 and watch closely — it is the most likely place for low-precision
     quantization to cause trouble, because the FFT mixes all points together.)*
  2. **The local path.** In parallel, a simple per-point linear function (a
     "1×1 convolution") acts directly on the curve. This handles the sharp,
     local details that the discarded high frequencies would have carried.

  The two paths are added, and a smooth nonlinear function (GeLU, a standard
  activation that lets the model represent curved, non-straight-line behavior)
  is applied. ("Nonlinear" again just means not a straight-line relationship.)

**(c) Projection layer.** After the 4 Fourier layers, a final tiny per-point
function squeezes the width-64 information back down to **one number per point** —
the predicted fluid speed `u(x, 1)`.

That is the entire model: **lift → 4 Fourier layers → project**.

### Proposed small configuration (to be locked in Phase 4)

| Knob | Proposed value | Why |
|---|---|---|
| Fourier layers | 4 | matches the paper; deep enough, still small |
| Width (channels) | 64 | matches the paper |
| Kept frequencies (modes) | 16 | matches the paper |
| Approx. parameter count | ~0.5 million | small by modern standards; good for edge/quantization |

We may shrink this further (e.g., width 32) if we want an even smaller "edge"
model to quantize, but we will first reproduce the paper's number at the paper's
size, then report any further shrinking honestly.

---

## 5. What success looks like in Phase 4 (forward reference)

Before any quantization, we must show our plain FP32 (full 32-bit precision) FNO
actually works. The check: train it on this exact setup and reach a **relative L2
error** in the same ballpark the paper reports for Burgers. The original FNO paper
(Li et al., Table 3) reports a relative L2 test error of about **0.0018** (0.18%)
for resolutions 256–1024; a later note shows that switching the activation from
ReLU to GELU lowers it further to about **0.0007**. (Note: an earlier draft of
this file said the target was ~0.013–0.016; that was a misread of the paper's
table, corrected here after checking the real number — the FNO Burgers error is
~0.0018, not ~0.015.) "Relative L2 error" means: the size of the prediction's
mistake divided by the size of the true answer — smaller is better, 0 is perfect.
If we land near ~0.001–0.003, our model and data are trustworthy and we can move
on to the quantization study.

---

## 6. What stays fixed (honest-benchmarking note)

Following McGreivy & Hakim (Phase 1), these are pinned for every experiment so
comparisons are fair:

- The PDE setup above (viscosity, domain, boundary, target time) never changes.
- Random seeds are fixed, and every reported number is averaged over at least
  3 seeds (mean ± standard deviation).
- Every speed or accuracy claim is made against both a properly-tuned classical
  numerical solver (built in Phase 3) and the FP32 FNO at matched accuracy.

---

## Sources for the verified setup values

- Li et al., FNO (Burgers' setup, viscosity, initial-condition field, architecture,
  reported error): https://arxiv.org/abs/2010.08895
- McGreivy & Hakim (honest-benchmarking discipline): https://www.nature.com/articles/s42256-024-00897-5
