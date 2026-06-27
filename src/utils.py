"""
utils.py
========

Small shared helpers used in training and later phases:

  - LpLoss            : the relative L2 error, used both as the training loss and
                        as the reported accuracy metric. It is "scale-invariant"
                        (it divides by the size of the true answer), which is why
                        it copes fine with our very small-amplitude targets.
  - Normalizer        : rescales data to a friendly size (roughly std 1) and back.
                        We feed the model nicely-scaled numbers; this helps
                        training AND later helps INT8 quantization, which works
                        best when the numbers flowing through the model are ~1 in
                        size rather than ~0.01.
  - set_seed          : fix all random seeds so a run is exactly reproducible.
  - load_split        : load one of the train/val/test .npz files as tensors.
"""

import os

import numpy as np
import torch


class LpLoss:
    """
    Relative L2 error:  ||prediction - truth|| / ||truth||, averaged over a batch.

    A value of 0 is perfect. 0.015 means the typical mistake is about 1.5% of the
    size of the true answer. This is exactly the number the FNO paper reports.
    """

    def __init__(self):
        pass

    def __call__(self, pred, truth):
        # pred, truth: (batch, N, 1). Flatten the per-sample signal.
        b = pred.shape[0]
        pred = pred.reshape(b, -1)
        truth = truth.reshape(b, -1)
        diff = torch.linalg.norm(pred - truth, dim=1)
        denom = torch.linalg.norm(truth, dim=1)
        return torch.mean(diff / denom)


class Normalizer:
    """
    Remember the mean and standard deviation of some training data, so we can
    rescale to roughly std 1 (`encode`) and undo it later (`decode`).
    """

    def __init__(self, data):
        self.mean = float(data.mean())
        self.std = float(data.std()) + 1e-8  # +tiny to never divide by zero

    def encode(self, x):
        return (x - self.mean) / self.std

    def decode(self, x):
        return x * self.std + self.mean

    def state(self):
        return {"mean": self.mean, "std": self.std}


def set_seed(seed):
    """Fix every random source we use, so results are reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(data_dir, name):
    """
    Load data/burgers_<name>.npz and return (u0, uT) as float32 tensors shaped
    (n_samples, N, 1), ready for the model.
    """
    path = os.path.join(data_dir, f"burgers_{name}.npz")
    d = np.load(path)
    u0 = torch.tensor(d["u0"], dtype=torch.float32).unsqueeze(-1)  # (n, N, 1)
    uT = torch.tensor(d["uT"], dtype=torch.float32).unsqueeze(-1)  # (n, N, 1)
    return u0, uT
