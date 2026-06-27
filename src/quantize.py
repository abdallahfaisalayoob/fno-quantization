"""
quantize.py
===========

Transparent INT8 / FP16 quantization tools for studying what quantization does to
the FNO (Phase 5). We use "fake quantization": take a real-valued tensor, squeeze
it onto the values a low-precision number can hold, then expand it back. The
result is the exact set of numbers a real low-precision model would compute with,
so the accuracy we measure this way is the accuracy real low-precision inference
would give. The advantage over PyTorch's built-in INT8 (which refuses to touch
the FFT and the complex Fourier weights) is that WE can quantize any part we like
— including the Fourier layer — which is exactly what we want to study.

Definitions (first use):
  - "INT8" = 8-bit integer; can represent 256 distinct values.
  - "scale" = the real size of one integer step. We pick it so the largest value
    in the group maps to the largest integer.
  - "symmetric" = the integer range is centred on zero (-127..127); suits weights.
  - "group" / "keep dims" = which slices get their own scale. Weights use a scale
    per output channel. Activations use a scale per input SAMPLE (so the result
    does not depend on how many inputs we happen to process at once — this matches
    an edge device handling one input at a time). Optionally activations can also
    use a scale per feature channel; we test that as a what-if.
"""

import copy

import torch


def round_fp16(x):
    """
    Round a tensor to 16-bit floating point (FP16) precision and back to FP32.
    Measures the *precision* effect of FP16 without needing FP16 hardware (this
    cloud CPU has none). FP16 keeps ~3-4 significant digits and a wide exponent
    range, so for our O(1) activations it is expected to be nearly lossless.
    Complex tensors are rounded part-by-part.
    """
    if torch.is_complex(x):
        return torch.complex(x.real.half().float(), x.imag.half().float())
    return x.half().float()


def fake_quantize(x, bits=8, keep_dims=None):
    """
    Round a tensor to `bits`-bit integers (symmetric) and back to real values.

    keep_dims: which axes get their own separate scale. None means one scale for
    the whole tensor. For example keep_dims=[0] gives a separate scale per item
    along axis 0 (e.g. per sample, or per output channel).
    """
    qmax = 2 ** (bits - 1) - 1      # e.g. 127 for 8 bits
    qmin = -qmax - 1               # e.g. -128

    if keep_dims is None:
        scale = x.abs().amax().clamp(min=1e-12) / qmax
    else:
        reduce_dims = [d for d in range(x.dim()) if d not in keep_dims]
        scale = x.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-12) / qmax

    q = torch.clamp(torch.round(x / scale), qmin, qmax)   # the integer codes
    return q * scale                                       # back to real values


def fake_quantize_ste(x, bits=8, keep_dims=None):
    """
    Same rounding as `fake_quantize`, but with a "straight-through estimator" for
    training: the forward value is rounded, while the gradient passes straight
    through as if no rounding happened (rounding has zero gradient, which would
    otherwise block learning). This is the standard trick that makes
    quantization-aware training (QAT) possible.
    """
    q = fake_quantize(x, bits, keep_dims)
    return x + (q - x).detach()        # forward = q ; backward = identity


# ----------------------------------------------------------------------------
# Weight quantization (per output channel)
# ----------------------------------------------------------------------------
def quantize_fno_weights(model, bits=8, which=("linear", "conv", "spectral"),
                         per_channel=True):
    """
    Return a COPY of the FNO with the chosen parts' weights fake-quantized.

    `which` selects which weights to quantize:
      - "linear"   : the lift and projection layers (fc0, fc1, fc2)
      - "conv"     : the local 1x1 conv paths inside the Fourier layers
      - "spectral" : the COMPLEX Fourier-layer weights (the FFT path).
    This lets us turn quantization on/off for the FFT path independently.
    """
    m = copy.deepcopy(model)
    lin_keep = [0] if per_channel else None     # Linear/Conv weight: dim 0 = output channel
    spec_keep = [1] if per_channel else None    # spectral weight (in, out, modes): dim 1 = output

    with torch.no_grad():
        if "linear" in which:
            for lin in [m.fc0, m.fc1, m.fc2]:
                lin.weight.data = fake_quantize(lin.weight.data, bits, lin_keep)
        if "conv" in which:
            for conv in m.local_layers:
                conv.weight.data = fake_quantize(conv.weight.data, bits, lin_keep)
        if "spectral" in which:
            for sc in m.spectral_layers:
                w = sc.weights.data                       # complex (in, out, modes)
                wr = fake_quantize(w.real, bits, spec_keep)
                wi = fake_quantize(w.imag, bits, spec_keep)
                sc.weights.data = torch.complex(wr, wi)
    return m


# ----------------------------------------------------------------------------
# Simulated low-precision inference (static weights, runtime activation quant)
# ----------------------------------------------------------------------------
class QuantizedFNO(torch.nn.Module):
    """
    A simulated low-precision version of the FNO. It reuses a trained model but,
    during the forward pass, squeezes the chosen tensors onto the target precision
    and back ("fake quant"), so we measure exactly the accuracy a real
    low-precision model would have. Flags isolate the FFT's role:

      - precision     : "int8" or "fp16".
      - quant_weights : quantize the weights (per output channel, INT8 case).
      - quant_acts    : quantize the activations. Scale is read per SAMPLE from
                        that sample's own largest value at runtime (calibration
                        free, batch-size independent, matches batch=1 edge use).
      - quant_fft_io  : ALSO quantize the signal coming OUT of the inverse FFT.
                        The FFT itself always runs in float (no hardware does an
                        INT8 FFT). The gap between this on and off is exactly the
                        price of forcing the Fourier-layer output through INT8.
      - act_per_channel : what-if; give each feature channel its own activation
                        scale (more robust to outliers) instead of one per sample.
    """

    def __init__(self, model, weight_bits=8, act_bits=8, quant_weights=True,
                 quant_acts=True, quant_fft_io=True, per_channel=True,
                 act_per_channel=False, precision="int8"):
        super().__init__()
        self.precision = precision
        if precision == "fp16":
            self.model = copy.deepcopy(model)
            with torch.no_grad():
                for p in self.model.parameters():
                    p.data = round_fp16(p.data)
        elif quant_weights:
            self.model = quantize_fno_weights(
                model, bits=weight_bits,
                which=("linear", "conv", "spectral"), per_channel=per_channel)
        else:
            self.model = copy.deepcopy(model)
        self.act_bits = act_bits
        self.quant_acts = quant_acts
        self.quant_fft_io = quant_fft_io
        self.act_per_channel = act_per_channel

    def _aq(self, x, channel_dim):
        """Round an activation to the target precision. Per-sample scale (dim 0),
        plus per-channel if act_per_channel is set."""
        if self.precision == "fp16":
            return round_fp16(x) if self.quant_acts else x
        if not self.quant_acts:
            return x
        keep = [0, channel_dim] if self.act_per_channel else [0]
        return fake_quantize(x, self.act_bits, keep_dims=keep)

    def forward(self, x):
        import torch.nn.functional as F
        m = self.model
        grid = m._grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)

        x = m.fc0(x)
        x = self._aq(x, channel_dim=2)     # (B, N, width): channels last
        x = x.permute(0, 2, 1)

        for spectral, local in zip(m.spectral_layers, m.local_layers):
            x1 = spectral(x)               # FFT -> weights -> inverse FFT (float)
            if self.quant_fft_io:
                x1 = self._aq(x1, channel_dim=1)
            x2 = local(x)
            x = F.gelu(x1 + x2)
            x = self._aq(x, channel_dim=1)  # (B, width, N): channels dim 1

        x = x.permute(0, 2, 1)
        x = F.gelu(m.fc1(x))
        x = self._aq(x, channel_dim=2)
        x = m.fc2(x)
        return x


# ----------------------------------------------------------------------------
# Quantization-aware training wrapper (live weights + straight-through quant)
# ----------------------------------------------------------------------------
class QATModel(torch.nn.Module):
    """
    Wrapper for quantization-aware training. Holds a normal (FP32, trainable) FNO,
    but during the forward pass fake-quantizes weights and activations exactly as
    the deployed INT8 model would (using the straight-through trick so gradients
    flow). Training this lets the weights adapt so the model stays accurate once it
    is really run in INT8. The FFT stays float, as in deployment. Activation scales
    are per-sample, matching the deployed model.
    """

    def __init__(self, model, w_bits=8, a_bits=8, per_channel=True):
        super().__init__()
        self.model = model          # live FP32 parameters get optimized
        self.w_bits = w_bits
        self.a_bits = a_bits
        self.per_channel = per_channel

    def _wq(self, w, out_dim):
        return fake_quantize_ste(w, self.w_bits, [out_dim] if self.per_channel else None)

    def _aq(self, a):
        return fake_quantize_ste(a, self.a_bits, keep_dims=[0])   # per-sample

    def forward(self, x):
        import torch.nn.functional as F
        m = self.model
        grid = m._grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)

        x = F.linear(x, self._wq(m.fc0.weight, 0), m.fc0.bias)
        x = self._aq(x)
        x = x.permute(0, 2, 1)

        for spectral, local in zip(m.spectral_layers, m.local_layers):
            wr = fake_quantize_ste(spectral.weights.real, self.w_bits,
                                   [1] if self.per_channel else None)
            wi = fake_quantize_ste(spectral.weights.imag, self.w_bits,
                                   [1] if self.per_channel else None)
            w = torch.complex(wr, wi)
            N = x.shape[-1]
            x_ft = torch.fft.rfft(x)
            out_ft = torch.zeros(x.shape[0], spectral.out_channels, N // 2 + 1,
                                 dtype=torch.cfloat, device=x.device)
            out_ft[:, :, : spectral.modes] = torch.einsum(
                "bix,iox->box", x_ft[:, :, : spectral.modes], w)
            x1 = torch.fft.irfft(out_ft, n=N)
            x1 = self._aq(x1)

            x2 = F.conv1d(x, self._wq(local.weight, 0), local.bias)
            x = F.gelu(x1 + x2)
            x = self._aq(x)

        x = x.permute(0, 2, 1)
        x = F.gelu(F.linear(x, self._wq(m.fc1.weight, 0), m.fc1.bias))
        x = self._aq(x)
        x = F.linear(x, self._wq(m.fc2.weight, 0), m.fc2.bias)
        return x


def weight_dynamic_range(model):
    """
    Report the spread (max |value|) and std for each weight group. A wide spread
    means INT8's fixed steps are stretched thin -> more error. Helps explain WHY
    a part is or isn't sensitive to INT8.
    """
    info = {}
    lin = torch.cat([m.weight.data.flatten() for m in [model.fc0, model.fc1, model.fc2]])
    info["linear"] = (lin.abs().max().item(), lin.std().item())
    conv = torch.cat([c.weight.data.flatten() for c in model.local_layers])
    info["conv"] = (conv.abs().max().item(), conv.std().item())
    sr = torch.cat([s.weights.data.real.flatten() for s in model.spectral_layers])
    si = torch.cat([s.weights.data.imag.flatten() for s in model.spectral_layers])
    sp = torch.cat([sr, si])
    info["spectral"] = (sp.abs().max().item(), sp.std().item())
    return info
