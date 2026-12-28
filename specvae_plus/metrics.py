"""Original four scores, per 100-sample ensemble. Batch shapes are B,S,H,C and B,H,C."""

import torch

METRICS = ("CRPS", "QICE_pct", "MAE", "MSE")


class Scores:
    def __init__(self):
        self.n = 0
        self.sums = 0
        self.counts = 0

    def add(self, draws, target):
        if draws.ndim != 4 or draws[:, 0].shape != target.shape or draws.size(1) != 100:
            raise ValueError("Expected 100 forecasts per target")
        x = draws.movedim(1, -1).contiguous()
        residual = x.mean(-1) - target
        z = x.sort(dim=-1).values
        w = torch.arange(100, device=x.device, dtype=x.dtype) * 2 - 99
        crps = (x - target[..., None]).abs().mean(-1) - (z * w).sum(-1) / 10000
        self.sums = self.sums + torch.stack(
            [a.double().sum() for a in (crps, residual.abs(), residual.square())]
        )
        # NumPy linear percentiles for S=100. Ties go to the lower bin.
        q = torch.arange(1, 10, device=x.device, dtype=torch.float64) * 9.9
        levels = torch.lerp(z[..., q.long()].double(), z[..., q.ceil().long()].double(), q.frac())
        index = (target[..., None] > levels).sum(-1)
        self.counts = self.counts + torch.bincount(index.flatten(), minlength=10)
        self.n += target.numel()

    def result(self):
        if not self.n or self.counts.sum().item() != self.n or not torch.isfinite(self.sums).all():
            raise ValueError("Incomplete or invalid forecasts")
        crps, mae, mse = (self.sums / self.n).tolist()
        qice = (100 * self.counts.double() / self.n - 10).abs().mean().item()
        return dict(zip(METRICS, (crps, qice, mae, mse)))
