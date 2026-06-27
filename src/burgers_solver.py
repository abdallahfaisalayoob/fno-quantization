"""
burgers_solver.py
=================

Ground-truth solver and data generator for the 1D viscous Burgers' equation.

Plain-language overview (read this first):

We want training data for a machine-learning model. Each training example is a
pair: (a starting shape of the fluid, the shape one second later). To make these
pairs we need a trustworthy way to compute "the shape one second later" from
"the starting shape". That is what this file does.

This file contains THREE things:

  1. `sample_grf`        -- a generator for random, smooth, periodic starting
                            shapes (the "initial conditions"). It copies the
                            random-field recipe from the original FNO paper.

  2. `solve_burgers`     -- the numerical solver. It is a "pseudo-spectral"
                            method: it does the calculus (derivatives) in the
                            frequency domain using the FFT, and steps forward in
                            time. This is the solver we trust to make the data,
                            and later it is also our classical speed baseline.

  3. `cole_hopf_exact`   -- an almost-exact reference solution, used ONLY to
                            check that the solver above is correct. Burgers'
                            equation has a famous trick (the Cole-Hopf
                            transformation) that turns it into the simple heat
                            equation, which we can solve exactly. We never need
                            it for data; it is our independent "answer key".

Why a pseudo-spectral solver and not a downloaded dataset?
  - The boundaries are periodic (the line wraps into a loop). For periodic
    problems the FFT-based spectral method is the natural, standard, and very
    accurate choice.
  - Writing it from scratch (a few lines) means every number in this project is
    something we can explain, with no hidden external dataset.

Every term is defined the first time it appears. Equations match the FNO paper
(Li et al., 2021, arXiv:2010.08895): the 1D viscous Burgers' equation
    du/dt + d/dx (u^2 / 2) = nu * d^2u/dx^2,
on the line x in [0, 1) with periodic boundaries and viscosity nu = 0.1.
"""

import numpy as np


# ----------------------------------------------------------------------------
# Grid and wavenumber helpers
# ----------------------------------------------------------------------------
def _wavenumbers(N):
    """
    Return the angular wavenumbers for an N-point periodic grid on [0, 1).

    "Wavenumber" = which wave (how many full wiggles fit in the domain). The FFT
    represents any curve as a sum of waves exp(i * kappa * x); `kappa` is the
    list of those wave speeds. For a domain of length 1, kappa = 2*pi*(integer).
    """
    # np.fft.fftfreq(N, d=1/N) gives the signed integer mode numbers
    # [0, 1, 2, ..., N/2-1, -N/2, ..., -1]. Multiply by 2*pi for angular form.
    return 2.0 * np.pi * np.fft.fftfreq(N, d=1.0 / N)


def grid(N):
    """Return the N evenly spaced grid points x_n = n/N on [0, 1)."""
    return np.arange(N) / N


def spectral_project(u_hi, N):
    """
    Re-sample a high-resolution curve onto a coarser N-point grid by keeping
    only its lowest N/2 frequencies. This is the clean ("no aliasing") way to
    move a curve to a coarser grid: we simply drop the frequencies the coarse
    grid cannot represent, rather than picking every k-th point (which would
    fold high frequencies back onto low ones and corrupt the result).
    """
    Nhi = u_hi.shape[-1]
    Uh = np.fft.rfft(u_hi, axis=-1)
    Uc = Uh[..., : N // 2 + 1] * (N / Nhi)  # rescale for irfft at length N
    return np.fft.irfft(Uc, n=N, axis=-1)


# ----------------------------------------------------------------------------
# 1. Random initial conditions (the Gaussian random field from the FNO paper)
# ----------------------------------------------------------------------------
def sample_grf(N, n_samples, rng):
    """
    Draw `n_samples` random starting shapes on an N-point grid.

    These come from the same recipe as the FNO paper:
        u0 ~ Normal( mean = 0, covariance = 625 * (-Laplacian + 25)^(-2) ).

    In plain words: a generator of smooth, wavy, periodic curves with average
    value zero. The math constant 625 sets the height of the waves; the
    "(-Laplacian + 25)^(-2)" part makes high-frequency jagged noise unlikely, so
    the curves come out smooth rather than spiky.

    We build each curve directly in the frequency domain. Each wave (frequency)
    gets a random size drawn so that its average squared size equals the target
    variance for that frequency. We zero the average (the "mean") because the
    reference FNO implementation does, and because it makes our exact Cole-Hopf
    check below clean.

    Returns an array of shape (n_samples, N): each row is one starting shape.
    """
    assert N % 2 == 0, "N must be even for this real-FFT construction."

    # Non-negative wavenumbers used by the real FFT: modes 0, 1, ..., N/2.
    modes = np.arange(0, N // 2 + 1)
    kappa = 2.0 * np.pi * modes

    # Target variance per frequency (the covariance's eigenvalues).
    # lam_k = 625 / (kappa^2 + 25)^2 . This is exactly the FNO measure above.
    lam = 625.0 / (kappa**2 + 25.0) ** 2
    lam[0] = 0.0  # zero out the average -> mean-zero curves

    # Random complex amplitude for each frequency, scaled so E|c_k|^2 = lam_k.
    a = rng.standard_normal((n_samples, modes.size))
    b = rng.standard_normal((n_samples, modes.size))
    c = np.sqrt(lam) * (a + 1j * b) / np.sqrt(2.0)

    # A real curve needs its frequency-0 and (for even N) its top frequency to
    # be real numbers. We enforce that here.
    c[:, 0] = 0.0
    c[:, -1] = c[:, -1].real

    # Inverse real-FFT turns the frequency amplitudes back into curves.
    # The factor N matches numpy's FFT scaling so the variance comes out right.
    u0 = np.fft.irfft(N * c, n=N, axis=-1)
    return u0


def grf_target_spectrum(N):
    """
    Return (modes, lam) the target variance per non-negative frequency.
    Used by the validation script to check the generator is correct.
    """
    modes = np.arange(0, N // 2 + 1)
    kappa = 2.0 * np.pi * modes
    lam = 625.0 / (kappa**2 + 25.0) ** 2
    lam[0] = 0.0
    return modes, lam


# ----------------------------------------------------------------------------
# 2. The pseudo-spectral solver (our trusted ground-truth + classical baseline)
# ----------------------------------------------------------------------------
def _nonlinear_term(u_hat, kappa, dealias):
    """
    Compute the nonlinear part of Burgers' equation in the frequency domain.

    Burgers' equation is  du/dt = -d/dx(u^2/2) + nu * d^2u/dx^2 .
    The "-d/dx(u^2/2)" piece is the hard, self-carrying part. We compute it the
    "pseudo-spectral" way: go back to the normal curve, square it, return to the
    frequency domain, then take the x-derivative (a multiply by i*kappa there).

    `dealias` is a True/False mask that throws away the very highest frequencies.
    Squaring a curve creates new high frequencies that the grid cannot represent;
    deleting the top third of them ("the 2/3 rule") prevents that error from
    folding back and corrupting the answer. This is standard practice.
    """
    u = np.fft.ifft(u_hat).real          # back to a normal curve
    f_hat = np.fft.fft(0.5 * u * u)      # frequency form of u^2 / 2
    f_hat *= dealias                      # drop the unrepresentable top third
    return -1j * kappa * f_hat            # the x-derivative, with a minus sign


def solve_burgers(u0, nu=0.1, t_final=1.0, n_steps=2000, save_every=None):
    """
    Solve 1D viscous Burgers' equation from starting shape(s) `u0` to time
    `t_final`, using a pseudo-spectral method with integrating-factor RK4.

    Parameters
    ----------
    u0 : array (N,) or (batch, N)
        One or many starting shapes.
    nu : float
        Viscosity (stickiness). Default 0.1, matching the FNO paper.
    t_final : float
        How long to simulate. Default 1.0 (one second), matching the paper.
    n_steps : int
        Number of equal time steps. More steps = more accurate, slower.
    save_every : int or None
        If given, also return snapshots every `save_every` steps (for plotting
        how the solution evolves). If None, return only the final state.

    Returns
    -------
    If save_every is None:  array same shape as u0  -- the solution at t_final.
    Else: (final, times, snapshots) for visualisation.

    How the time stepping works (plain language):
      The equation has two parts. The "diffusion" part (the nu term) is stiff,
      meaning it forces tiny time steps if handled naively. But in the frequency
      domain the diffusion part has an EXACT solution: each frequency just shrinks
      by a fixed factor every step. We factor that exact shrinkage out (the
      "integrating factor"), and only do numerical work on the harder nonlinear
      part, using the classic 4th-order Runge-Kutta (RK4) recipe. This is both
      accurate and stable.
    """
    single = (u0.ndim == 1)
    if single:
        u0 = u0[None, :]
    batch, N = u0.shape

    kappa = _wavenumbers(N)
    # The exact diffusion operator in the frequency domain: each frequency decays
    # like exp(-nu * kappa^2 * t). L is its rate; E and E2 are the exact shrink
    # factors over a full step h and a half step h/2.
    L = -nu * kappa**2
    h = t_final / n_steps
    E = np.exp(h * L)
    E2 = np.exp(h * L / 2.0)

    # 2/3 dealiasing mask: keep the lowest 2/3 of frequencies, zero the rest.
    cutoff = N // 3
    dealias = np.ones(N)
    dealias[cutoff : N - cutoff + 1] = 0.0

    u_hat = np.fft.fft(u0, axis=1)

    snapshots, times = [], []
    if save_every is not None:
        snapshots.append(u0.copy())
        times.append(0.0)

    def Nl(uh):
        return _nonlinear_term(uh, kappa, dealias)

    # Integrating-factor RK4. When nu=0 (L=0, E=E2=1) this is ordinary RK4.
    for step in range(n_steps):
        k1 = Nl(u_hat)
        u1 = E2 * u_hat + (h / 2.0) * E2 * k1
        k2 = Nl(u1)
        u2 = E2 * u_hat + (h / 2.0) * k2
        k3 = Nl(u2)
        u3 = E * u_hat + h * E2 * k3
        k4 = Nl(u3)
        u_hat = E * u_hat + (h / 6.0) * (E * k1 + 2 * E2 * k2 + 2 * E2 * k3 + k4)

        if save_every is not None and (step + 1) % save_every == 0:
            snapshots.append(np.fft.ifft(u_hat, axis=1).real.copy())
            times.append((step + 1) * h)

    final = np.fft.ifft(u_hat, axis=1).real
    if single:
        final = final[0]

    if save_every is None:
        return final
    snaps = np.stack(snapshots, axis=0)  # (n_snaps, batch, N)
    if single:
        snaps = snaps[:, 0, :]
    return final, np.array(times), snaps


# ----------------------------------------------------------------------------
# 3. Cole-Hopf exact reference (the independent answer key, for checking only)
# ----------------------------------------------------------------------------
def cole_hopf_exact(u0, nu=0.1, t_final=1.0):
    """
    Almost-exact solution of viscous Burgers' equation, valid for mean-zero
    periodic starting shapes. Used ONLY to verify `solve_burgers`.

    The Cole-Hopf transformation: if we set  u = -2*nu * (phi_x / phi),  then the
    hard nonlinear Burgers' equation becomes the simple linear heat equation
    phi_t = nu * phi_xx for the helper function phi. The heat equation we can
    solve exactly in the frequency domain (each frequency just decays). So:

      step 1: from u0, build phi at time 0:  phi0 = exp( -(1/(2 nu)) * U0 ),
              where U0 is the running integral of u0 (its antiderivative).
      step 2: evolve phi exactly to t_final via the heat equation.
      step 3: convert back:  u = -2*nu * phi_x / phi.

    This is exact apart from how well the smooth curve phi is represented on the
    grid, which is extremely accurate. It is our gold-standard answer key.

    Works for any number of starting shapes (rows).
    """
    single = (u0.ndim == 1)
    if single:
        u0 = u0[None, :]
    batch, N = u0.shape
    kappa = _wavenumbers(N)

    # Mean-zero check: Cole-Hopf stays periodic only if the average of u0 is ~0.
    mean_abs = np.abs(u0.mean(axis=1)).max()
    assert mean_abs < 1e-8, (
        f"cole_hopf_exact needs mean-zero inputs (got max |mean| = {mean_abs:.2e})."
    )

    u0_hat = np.fft.fft(u0, axis=1)

    # Antiderivative U0 = integral of u0. In the frequency domain, integrating is
    # dividing by (i*kappa) for every frequency except 0. The frequency-0 piece
    # (an additive constant) is free; it cancels later in phi_x/phi, so set it 0.
    inv_ik = np.zeros_like(kappa, dtype=complex)
    nz = kappa != 0
    inv_ik[nz] = 1.0 / (1j * kappa[nz])
    U0 = np.fft.ifft(u0_hat * inv_ik, axis=1).real

    phi0 = np.exp(-U0 / (2.0 * nu))

    # Exact heat-equation evolution of phi to t_final.
    phi0_hat = np.fft.fft(phi0, axis=1)
    decay = np.exp(-nu * kappa**2 * t_final)
    phi_hat = phi0_hat * decay
    phi = np.fft.ifft(phi_hat, axis=1).real
    phi_x = np.fft.ifft(1j * kappa * phi_hat, axis=1).real

    u = -2.0 * nu * phi_x / phi
    if single:
        u = u[0]
    return u


if __name__ == "__main__":
    # Tiny smoke test so running this file directly does something sensible.
    rng = np.random.default_rng(0)
    N = 256
    u0 = sample_grf(N, 3, rng)
    uT = solve_burgers(u0, n_steps=2000)
    uT_ref = cole_hopf_exact(u0)
    rel = np.linalg.norm(uT - uT_ref) / np.linalg.norm(uT_ref)
    print(f"smoke test: relative L2 difference solver-vs-ColeHopf = {rel:.3e}")
