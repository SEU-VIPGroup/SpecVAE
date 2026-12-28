"""Affine reversible instance normalization for standalone [batch, time, channel] inputs."""
import torch
from torch import nn


class RevIN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.eps = 1e-5
        self.affine = True
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == "norm":
            self.mean = x.mean(1, keepdim=True).detach()
            variance = x.var(1, keepdim=True, unbiased=False)
            self.stdev = (variance + self.eps).sqrt().detach()
            return (x - self.mean) / self.stdev * self.affine_weight + self.affine_bias
        if mode == "denorm":
            z = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
            return z * self.stdev + self.mean
        raise ValueError(f"Unknown RevIN mode {mode!r}")
