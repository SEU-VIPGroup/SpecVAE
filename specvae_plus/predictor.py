"""Portable, self-contained inference for a fitted SpecVAE+."""

from dataclasses import asdict

import torch
from torch import nn

from .calibration import ResidualMap, corrected, stages, transport
from .model import ModelConfig, SpecVAEPlus
from .ranks import remap


class Predictor(nn.Module):
    """Bundle the selected core, calibration buffers and training-set statistics."""

    def __init__(self, core, policy, lower, table=None, ranks=None, mean=None, std=None):
        super().__init__()
        self.core = core
        self.policy = policy
        self.table = table
        self.register_buffer("lower", lower)
        self.register_buffer("ranks", ranks)
        self.register_buffer("mean", torch.zeros_like(lower) if mean is None else mean)
        self.register_buffer("std", torch.ones_like(lower) if std is None else std)

    @torch.no_grad()
    def sample(self, history, num_samples=100, *, force_base=False):
        """Draw [B,S,H,C] paths from standardized [B,L,C] histories."""
        cfg = self.core.cfg
        if history.ndim != 3 or history.shape[1:] != (cfg.seq_len, cfg.n_vars):
            raise ValueError(f"Expected [batch, {cfg.seq_len}, {cfg.n_vars}]")
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        if force_base or self.core.disabled:
            return self.core.backbone.sample(history, num_samples)
        state = stages(self.core, history, num_samples)
        if self.policy["kind"] == "unadjusted":
            if self.table is None:
                return state["raw"]
            return transport(state["raw"], state["mu"], state["sd"], self.table)
        paths = corrected(
            history, state, self.core.adapter.period, self.policy, self.table, self.lower
        )
        return remap(paths, self.ranks)

    @torch.no_grad()
    def predict(self, history, num_samples=100):
        """Draw paths in input units using the scaler stored with the checkpoint."""
        x = torch.as_tensor(history, device=self.mean.device, dtype=self.mean.dtype)
        return self.sample((x - self.mean) / self.std, num_samples) * self.std + self.mean

    def save(self, path, **metadata):
        state = dict(
            config=asdict(self.core.cfg),
            period=self.core.adapter.period,
            disabled=self.core.disabled,
            policy=self.policy,
            state=self.state_dict(),
            metadata=metadata,
        )
        torch.save(state, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state"]
        core = SpecVAEPlus(ModelConfig(**checkpoint["config"]), checkpoint["period"])
        core.disabled = checkpoint["disabled"]
        table = None
        if "table.knots" in state:
            table = ResidualMap(state["table.edges"], state["table.knots"])
            for key in ("atoms", "coarse", "fine"):
                if f"table.{key}" in state:
                    table.register_buffer(key, state[f"table.{key}"])
        model = cls(core, checkpoint["policy"], state["lower"], table, state.get("ranks"))
        model.load_state_dict(state, strict=True)
        model.metadata = checkpoint["metadata"]
        return model.eval().to(device)
