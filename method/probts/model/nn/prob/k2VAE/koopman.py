"""Standalone patch MLP compatible with the K²VAE layer names used by SpecVAE."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, f_in, f_out, hidden_dim, hidden_layers, dropout, activation):
        super().__init__()
        nonlinearity = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]
        layers = []
        for _ in range(max(1, hidden_layers - 1)):
            layers.extend((nn.Linear(f_in, hidden_dim), nonlinearity(), nn.Dropout(dropout)))
            f_in = hidden_dim
        self.layers = nn.Sequential(*layers, nn.Linear(hidden_dim, f_out))

    def forward(self, x):
        return self.layers(x)
