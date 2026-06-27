"""
fno.py
======

A small Fourier Neural Operator (FNO) for 1D problems, written from scratch in
PyTorch so every line is explainable.

Plain-language reminder of what an FNO is (see docs/problem_setup.md for more):

  lift  ->  [ Fourier layer ] x 4  ->  project

  - "lift" turns the 1-number-per-point input into `width` channels of numbers
    (more room for the model to work).
  - each "Fourier layer" does two things in parallel and adds them:
      (1) a FREQUENCY path: FFT -> keep the lowest few frequencies -> multiply by
          learned weights -> inverse FFT. This captures big, smooth, global shape.
      (2) a LOCAL path: a per-point linear map (a 1x1 convolution). This captures
          sharp local detail.
    then a smooth nonlinearity (GELU) is applied.
  - "project" squeezes the channels back down to the 1-number-per-point answer.

The frequency path is the special, interesting part of an FNO, and it is exactly
the part our later quantization study will stress-test.

Design choices kept identical to the original FNO paper so we can reproduce its
accuracy:
  - 4 Fourier layers, width (channels) = 64, lowest 16 frequencies kept.
  - The input has TWO channels per point: the starting value u0(x) AND the
    position x itself. Telling the model "where" each point is, is a standard FNO
    trick that helps a little. (This is the only place our model takes more than
    the raw u0 as input.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    """
    The FREQUENCY path of a Fourier layer.

    Steps:
      1. FFT the signal to get its frequency content (complex numbers).
      2. Keep only the lowest `modes` frequencies (the slow, large-scale waves);
         throw the rest away. This is what makes the FNO efficient and smooth.
      3. Multiply those kept frequencies by learned weights. The weights mix the
         channels: for each kept frequency, a (in_channels x out_channels) matrix.
         Because frequency data is complex (has a real and an imaginary part), the
         weights are complex too.
      4. Inverse FFT back to a normal signal.
    """

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes  # how many low frequencies we keep

        # Learned complex weights, one (in x out) matrix per kept frequency.
        # We start them small (the 1/(in*out) scale) so training is stable.
        scale = 1.0 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def _complex_multiply(self, x_ft, weights):
        # For each kept frequency k: out[b, o, k] = sum_i x_ft[b, i, k] * W[i, o, k]
        # "b"=batch item, "i"=input channel, "o"=output channel, "x"=frequency.
        return torch.einsum("bix,iox->box", x_ft, weights)

    def forward(self, x):
        # x: (batch, in_channels, N)  -- a batch of multi-channel signals.
        batch, _, N = x.shape

        # 1. FFT (real input -> half the frequencies, the rest are mirror images).
        x_ft = torch.fft.rfft(x)  # (batch, in_channels, N//2 + 1), complex

        # 2.+3. Keep & transform the lowest `modes` frequencies; rest stay zero.
        out_ft = torch.zeros(
            batch, self.out_channels, N // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, : self.modes] = self._complex_multiply(
            x_ft[:, :, : self.modes], self.weights
        )

        # 4. Inverse FFT back to a normal signal of length N.
        return torch.fft.irfft(out_ft, n=N)


class FNO1d(nn.Module):
    """The whole small FNO: lift -> 4 Fourier layers -> project."""

    def __init__(self, modes=16, width=64, n_layers=4):
        super().__init__()
        self.modes = modes
        self.width = width
        self.n_layers = n_layers

        # Lift: 2 input channels (u0 value, position x) -> `width` channels.
        self.fc0 = nn.Linear(2, width)

        # The Fourier layers: each has a frequency path and a local path.
        self.spectral_layers = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(n_layers)]
        )
        self.local_layers = nn.ModuleList(
            [nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)]
        )

        # Project: width -> 128 -> 1 (the predicted value at each point).
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def _grid(self, shape, device):
        # Build the position coordinate x in [0,1) for each point, as an extra
        # input channel. shape = (batch, N, 1).
        batch, N = shape[0], shape[1]
        x = torch.linspace(0, 1, N + 1, device=device)[:-1]  # periodic: drop last
        return x.reshape(1, N, 1).repeat(batch, 1, 1)

    def forward(self, x):
        # x: (batch, N, 1)  -- the starting shape u0 sampled at N points.
        grid = self._grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)  # (batch, N, 2): value + position

        x = self.fc0(x)             # lift -> (batch, N, width)
        x = x.permute(0, 2, 1)      # -> (batch, width, N) for the layers

        for spectral, local in zip(self.spectral_layers, self.local_layers):
            x1 = spectral(x)        # frequency path
            x2 = local(x)           # local path
            x = F.gelu(x1 + x2)     # add and apply the smooth nonlinearity

        x = x.permute(0, 2, 1)      # back to (batch, N, width)
        x = F.gelu(self.fc1(x))     # project -> (batch, N, 128)
        x = self.fc2(x)             # -> (batch, N, 1)
        return x


def count_parameters(model):
    """Total number of learned numbers in the model (counts complex as 2)."""
    total = 0
    for p in model.parameters():
        n = p.numel()
        if torch.is_complex(p):
            n *= 2  # a complex number is two real numbers
        total += n
    return total


if __name__ == "__main__":
    m = FNO1d()
    x = torch.randn(4, 256, 1)
    y = m(x)
    print("output shape:", tuple(y.shape))
    print("parameter count:", count_parameters(m))
