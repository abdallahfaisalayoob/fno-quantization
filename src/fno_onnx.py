"""
fno_onnx.py
===========

An ONNX-exportable version of the trained FNO, for the real edge-deployment
benchmark (Phase 5).

Why this file exists: standard export tools (ONNX, and PyTorch's own INT8) refuse
to handle two things in our FNO -- the FFT, and the complex-number Fourier
weights. So a plain export of the model fails (we tried; it errors on the complex
weights). The fix here is a small piece of real maths:

  Our Fourier layer only keeps the lowest 16 frequencies. "Run an FFT, then throw
  away all but the lowest 16 frequencies" is the same as multiplying by a fixed
  16-row matrix (the lowest 16 rows of the Discrete Fourier Transform). The same
  is true of the inverse step. So we replace the FFT with two small, fixed,
  REAL-valued matrices. The result computes the identical function (verified to
  ~1e-5), but now uses only plain real matrix multiplies -- which ONNX exports
  happily AND which an INT8 runtime can actually accelerate.

This is also a genuine finding: writing a low-mode FNO's spectral layer as a
matrix is what makes it deployable in INT8 on a standard runtime at all.

The exportable model folds the input/output normalization inside, so the ONNX
file is self-contained: it maps a raw starting shape u0 straight to the raw
predicted solution u(.,1).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FNOExportable(nn.Module):
    def __init__(self, model, x_mean, x_std, y_mean, y_std, N=256,
                 spectral_as_matmul=False):
        super().__init__()
        # spectral_as_matmul:
        #   False -> express the Fourier layer with `einsum` (the natural way).
        #            ONNX's INT8 quantizer does NOT recognise Einsum, so the
        #            spectral weights stay FP32 and INT8 gives no benefit.
        #   True  -> express exactly the same maths with plain MatMul / batched
        #            MatMul. ONNX's quantizer DOES handle MatMul, so the spectral
        #            weights get quantized -> real size and speed gains. This flag
        #            is the deployment "recipe".
        self.spectral_as_matmul = spectral_as_matmul
        self.N = N
        self.modes = model.modes
        self.width = model.width
        self.n_layers = model.n_layers

        # reuse the trained pointwise/conv layers as-is (all real, ONNX-friendly)
        self.fc0 = model.fc0
        self.local_layers = model.local_layers
        self.fc1 = model.fc1
        self.fc2 = model.fc2

        # spectral weights -> real and imaginary parts as plain real tensors
        wr, wi = [], []
        for sc in model.spectral_layers:
            wr.append(sc.weights.data.real.clone())
            wi.append(sc.weights.data.imag.clone())
        self.spectral_wr = nn.ParameterList([nn.Parameter(w) for w in wr])
        self.spectral_wi = nn.ParameterList([nn.Parameter(w) for w in wi])

        # fixed DFT matrices for "FFT then keep lowest `modes`" and its inverse
        M = self.modes
        n = torch.arange(N).float()
        k = torch.arange(M).float()
        ang = 2 * np.pi * torch.outer(k, n) / N        # (M, N)
        Cr = torch.cos(ang)                            # forward, real part
        Ci = -torch.sin(ang)                           # forward, imaginary part
        IR = (2.0 / N) * torch.cos(ang); IR[0] *= 0.5  # inverse, real-part weights
        II = -(2.0 / N) * torch.sin(ang); II[0] *= 0   # inverse, imag-part weights
        self.register_buffer("Cr", Cr)
        self.register_buffer("Ci", Ci)
        self.register_buffer("IR", IR)
        self.register_buffer("II", II)

        # fixed position grid and normalization constants
        grid = (torch.arange(N).float() / N).reshape(1, N, 1)
        self.register_buffer("grid", grid)
        self.register_buffer("x_mean", torch.tensor(float(x_mean)))
        self.register_buffer("x_std", torch.tensor(float(x_std)))
        self.register_buffer("y_mean", torch.tensor(float(y_mean)))
        self.register_buffer("y_std", torch.tensor(float(y_std)))

    def forward(self, x):
        # x: (B, N, 1) raw starting shape
        x = (x - self.x_mean) / self.x_std
        grid = self.grid.expand(x.shape[0], -1, -1)
        x = torch.cat((x, grid), dim=-1)         # (B, N, 2)
        x = self.fc0(x)                          # (B, N, width)
        x = x.permute(0, 2, 1)                    # (B, width, N)

        for i, local in enumerate(self.local_layers):
            Wr, Wi = self.spectral_wr[i], self.spectral_wi[i]
            if self.spectral_as_matmul:
                # identical maths, written as MatMul / batched MatMul so ONNX's
                # INT8 quantizer engages the spectral weights.
                Xr = torch.matmul(x, self.Cr.t())            # (B, width, modes)
                Xi = torch.matmul(x, self.Ci.t())
                Xr_p, Xi_p = Xr.permute(2, 0, 1), Xi.permute(2, 0, 1)  # (modes,B,width)
                Wr_p, Wi_p = Wr.permute(2, 0, 1), Wi.permute(2, 0, 1)  # (modes,width,width)
                or_p = torch.bmm(Xr_p, Wr_p) - torch.bmm(Xi_p, Wi_p)
                oi_p = torch.bmm(Xr_p, Wi_p) + torch.bmm(Xi_p, Wr_p)
                out_r = or_p.permute(1, 2, 0)                 # (B, width, modes)
                out_i = oi_p.permute(1, 2, 0)
                x1 = torch.matmul(out_r, self.IR) + torch.matmul(out_i, self.II)
            else:
                # frequency path as einsum (the natural formulation)
                Xr = torch.einsum("bcn,kn->bck", x, self.Cr)   # (B, width, modes)
                Xi = torch.einsum("bcn,kn->bck", x, self.Ci)
                out_r = (torch.einsum("bik,iok->bok", Xr, Wr)
                         - torch.einsum("bik,iok->bok", Xi, Wi))
                out_i = (torch.einsum("bik,iok->bok", Xr, Wi)
                         + torch.einsum("bik,iok->bok", Xi, Wr))
                x1 = (torch.einsum("bck,kn->bcn", out_r, self.IR)
                      + torch.einsum("bck,kn->bcn", out_i, self.II))
            x2 = local(x)
            x = F.gelu(x1 + x2)

        x = x.permute(0, 2, 1)                    # (B, N, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        x = x * self.y_std + self.y_mean          # back to real units
        return x


def build_exportable(model, x_norm, y_norm, N=256, spectral_as_matmul=False):
    """Make an FNOExportable from a trained model and its normalizers."""
    m = FNOExportable(model, x_norm.mean, x_norm.std, y_norm.mean, y_norm.std,
                      N=N, spectral_as_matmul=spectral_as_matmul)
    m.eval()
    return m
