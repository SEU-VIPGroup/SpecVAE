"""Period discovery, harmonic continuation and residual spectra."""

import numpy as np
import torch
from torch import nn


def select_period(raw, context):
    """Shortest near-dominant autocorrelation peak with a half-cycle contrast."""
    if raw.ndim != 2 or len(raw) <= context:
        raise ValueError("Expected a training time series longer than the context")
    ac = np.zeros(context + 1, dtype=np.float64)
    for i in range(0, raw.shape[1], 32):
        z = raw[:, i : i + 32].astype(np.float64)
        z -= z.mean(0)
        n = len(z)
        fft = np.fft.rfft(z, n=2 * n, axis=0)
        cross = np.fft.irfft(abs(fft) ** 2, n=2 * n, axis=0)[: context + 1]
        power = np.concatenate((np.zeros_like(z[:1]), np.cumsum(z * z, axis=0)), axis=0)
        norm = 0.5 * (power[-1] - power[: context + 1] + power[-1 : -context - 2 : -1])
        ac += (cross / np.maximum(norm, 1e-10)).sum(1)
    ac /= raw.shape[1]
    peaks = [
        i
        for i in range(4, context)
        if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.3 and ac[i] - ac[i // 2] > 0.04
    ]
    top = max((ac[i] for i in peaks), default=0.0)
    return next((i for i in peaks if ac[i] >= 0.95 * top), 0)


def recover_period(raw, context):
    period = select_period(raw, context)
    if period:
        return period
    # For the weak-cycle case require two observations of the same phase.
    d = np.diff(raw.astype("float64"), axis=0)
    power = np.abs(np.fft.rfft(d, axis=0)) ** 2
    energy = power.mean(1)
    freq = np.fft.rfftfreq(len(d))
    band = (freq >= 2 / context) & (freq <= 1 / 8)
    if not band.any():
        return 0
    strongest = np.flatnonzero(band)[energy[band].argmax()]
    p = int(round(1 / freq[strongest]))
    if energy[strongest] < 20 * max(np.median(energy[band]), 1.0e-10):
        return 0

    def ac(lag):
        z = raw.astype("float64") - raw.mean(0, dtype="float64")
        a, b = z[:-lag], z[lag:]
        return (2 * (a * b).sum(0) / np.maximum((a * a + b * b).sum(0), 1.0e-10)).mean()

    return p if ac(p) > max(0.3, ac(p - 1), ac(p + 1)) else 0


def frequency_weights(length, reference):
    weights = reference.new_full((length // 2 + 1,), 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    return weights


def unit_power(power, n):
    weights = frequency_weights(n, power)
    return power / ((power * weights[:, None]).sum(-2, keepdim=True) / n).clamp_min(1e-12)


@torch.no_grad()
def fit_residuals(errors):
    """Estimate positive PSDs and a shrunk channel correlation from [origins,H,C]."""
    if errors.ndim != 3 or len(errors) < 2 or not torch.isfinite(errors).all():
        raise ValueError("Require finite calibration residuals from at least two origins")
    _, h, c = errors.shape
    z = errors.double()
    # Periodogram of zero-padded windows, no artificial end-to-start transitions.
    raw = torch.fft.rfft(z, n=2 * h, dim=1).abs().square().mean(0) / h
    active = z.square().mean((0, 1)) > 1e-10
    power = unit_power(torch.where(active, raw, torch.ones_like(raw)), 2 * h)
    power = 0.99 * power + 0.01
    flat = z.flatten(0, 1)
    flat = flat / flat.norm(dim=0).clamp_min(1e-12)
    matrix = flat.T @ flat
    matrix.fill_diagonal_(1.0)
    chol = torch.linalg.cholesky(
        0.95 * matrix + 0.05 * torch.eye(c, dtype=z.dtype, device=z.device)
    )
    return dict(power=power.float(), chol=chol.float())


@torch.no_grad()
def innovation_prior(raw, cfg, period):
    """Training-only temporal and channel covariance of seasonal prediction errors."""
    h, l = cfg.pred_len, cfg.seq_len
    n = min(64, (len(raw) - l) // h)
    if n < 2:
        raise ValueError("Need two residual windows")
    a = torch.from_numpy(raw)
    errors = []
    for start in range(len(a) - h * n, len(a), h):
        x = a[start - l : start]
        guess = x[-period:][torch.arange(h) % period] if period else x[-1:]
        err = a[start : start + h] - guess
        errors.append(err / err.square().mean(0, keepdim=True).clamp_min(1e-6).sqrt())
    return fit_residuals(torch.stack(errors))


class AdaptiveContinuation(nn.Module):
    """Filter full cycles and route both moments from observed spectral reliability."""

    def __init__(self, cfg, period):
        super().__init__()
        l, h, c = cfg.seq_len, cfg.pred_len, cfg.n_vars
        if not 0 <= period <= l:
            raise ValueError(period)
        self.period = period
        self.cycles = l // period if period else 1
        self.span = self.cycles * period if period else l
        f = torch.arange(1, self.span // 2 + 1)
        harmonic = (f % self.cycles == 0) if period else torch.zeros_like(f, dtype=torch.bool)
        # The full-cycle transform also represents slower differences between cycles.
        self.register_buffer("harmonic", harmonic.float()[:, None])
        self.register_buffer("phase", torch.arange(h) % self.span)
        self.retention = nn.Parameter(torch.where(harmonic, 0.65, -1.8)[:, None].repeat(1, c))
        self.prominence = nn.Parameter(torch.full((1, c), 0.25))
        t = torch.linspace(0, 1, h)
        self.register_buffer(
            "basis",
            torch.stack(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3), -1),
        )
        self.register_buffer("time", t[:, None])
        self.register_buffer("root_h", torch.arange(1, h + 1).float().sqrt()[:, None])
        self.profiles = nn.Parameter(torch.zeros(4, c, 5))
        self.router = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 5))
        nn.init.zeros_(self.router[-1].bias)
        nn.init.normal_(self.router[-1].weight, std=0.02)

    def forward(self, x):
        series = x[:, -self.span :]
        center = series.mean(1, keepdim=True)
        std = (series.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        z = (series - center) / std
        diff = z.diff(dim=1).square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
        if self.period:
            sp = torch.fft.rfft(z, dim=1)
            power = sp[:, 1:].abs().square()
            prominence = (power / power.mean(1, keepdim=True).clamp_min(1e-6)).log1p()
            retain = (self.retention + self.prominence * prominence).sigmoid()
            spec = torch.cat((sp[:, :1] * 0, sp[:, 1:] * retain), 1)
            periodic = torch.fft.irfft(spec, n=self.span, dim=1)
            if self.cycles > 1:
                reliability = (power * self.harmonic).sum(1, keepdim=True) / power.sum(
                    1, keepdim=True
                ).clamp_min(1e-6)
            else:
                # Use the previous cycle's overlapping fragment if only one full cycle fits.
                delta = x[:, self.period :] - x[:, : -self.period]
                if delta.size(1):
                    reliability = 1 / (1 + delta.square().mean(1, keepdim=True) / std.square())
                else:
                    reliability = 1 / (1 + diff.square())
        else:
            # Without a repeatable peak only a local level and diffusive uncertainty survive.
            periodic = z * 0
            reliability = 1 / (1 + diff.square())
        residual = z - periodic
        rms = residual.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()
        last = residual[:, -1:]
        recent = residual[:, -min(6, self.span) :].mean(1, keepdim=True)
        s = periodic.index_select(1, self.phase)
        phase_innovation = residual.index_select(1, self.phase)
        state = torch.stack(
            torch.broadcast_tensors(
                s, phase_innovation, last, recent, diff, reliability, rms, self.time
            ),
            -1,
        )
        params = self.router(state) + torch.einsum("hk,kcp->hcp", self.basis, self.profiles)
        gate_m, gate_s, persist, offset, log_scale = params.unbind(-1)
        # Saturating gates have exact zero and one regions. A low coherence suppresses reuse.
        prior = (reliability - 0.5) * 2
        gm = (1.1 * torch.sigmoid(gate_m + prior) - 0.05).clamp(0.0, 1.0)
        gs = (1.1 * torch.sigmoid(gate_s + prior) - 0.05).clamp(0.0, 1.0)
        if self.period:
            rho = persist.sigmoid()
            mean = s + rho * (0.5 * last + 0.5 * recent) + 0.5 * rms * offset.tanh()
            width = rms * (1 - rho.square()).clamp_min(0.01).sqrt()
        else:
            mean = last + 0.25 * offset.tanh()
            width = diff * self.root_h
        loc = center + mean * std
        scale = (std * width * (4 * (log_scale / 4).tanh()).exp()).clamp_min(1e-5)
        return loc, scale, gm, gs
