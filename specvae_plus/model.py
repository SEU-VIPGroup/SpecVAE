"""SpecVAE+ training objective and conditional ensemble generator."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from method.probts.model.nn.prob.k2VAE.SpecVAE_nn import SpecVAE
from .spectral import AdaptiveContinuation, unit_power


@dataclass
class ModelConfig:
    seq_len: int = 168
    pred_len: int = 192
    patch_len: int = 8
    dynamic_dim: int = 128
    hidden_layers: int = 2
    hidden_dim: int = 256
    n_vars: int = 7
    n_bands: int = 3
    cross_attn_dk: int = 32
    vol_hidden_dim: int = 64
    alpha_init: float = 0.1
    dropout: float = 0.1
    mask_temperature: float = 1.0


class ForecastBackbone(SpecVAE):
    def _build_uncertainty_map(self, band_sigmas):
        # The original map is diagnostic only, and costs [B*S,F,H,C] memory.
        # All predictive and reconstruction outputs remain the original ones.
        return None


def multiscale(x, y):
    """CRPS on first differences and disjoint time-block averages."""

    def score(a, b):
        return (a - b[:, None]).abs().mean() - 0.5 * (a[:, ::2] - a[:, 1::2]).abs().mean()

    terms = [score(x.diff(dim=2), y.diff(dim=1))]
    h = y.size(1)
    for k in sorted({6, 24, h}):
        if h % k == 0:
            terms.append(
                score(x.unflatten(2, (h // k, k)).mean(3), y.unflatten(1, (h // k, k)).mean(2))
            )
    return torch.stack(terms).mean()


def gaussian_crps(loc, scale, y):
    u = (loc - y) / scale
    return (loc - y) * torch.erf(u / math.sqrt(2)) + scale * (
        math.sqrt(2 / math.pi) * torch.exp(-0.5 * u.square()) - 1 / math.sqrt(math.pi)
    )


class SpectralScale(nn.Module):
    """One shared channel-wise gate interpolates in log standard deviation."""

    def __init__(self, cfg, period):
        super().__init__()
        self.period = period
        self.cycles = cfg.seq_len // period if period else 0
        self.short = cfg.seq_len // 4
        h = cfg.pred_len
        t = torch.arange(1, h + 1).float()
        self.register_buffer("time", (t / h)[:, None])
        self.register_buffer("diffusion", t.sqrt()[:, None])
        for name, length in [("long_band", cfg.seq_len), ("short_band", self.short)]:
            f = torch.fft.rfftfreq(length)[1:]
            # Demeaned level spectrum with first-difference frequency response.
            mask = torch.stack((f <= 1 / 24, (f > 1 / 24) & (f <= 1 / 6), f > 1 / 6)).float()
            self.register_buffer(name, mask * torch.sin(math.pi * f).square())
        if self.cycles >= 2:
            k = torch.arange(period)
            distance = (k[:, None] - k).abs()
            width = torch.minimum(distance, period - distance) / (period / 24)
            self.register_buffer("smooth", (-0.5 * width.square()).softmax(1))
            self.register_buffer("phase", torch.arange(h) % period)
        self.net = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def energy(x, bands):
        # Linear detrending prevents a large endpoint jump dominating EXG spectra.
        t = torch.linspace(0, 1, x.size(1), device=x.device, dtype=x.dtype)
        x = x - (x[:, -1:] - x[:, :1]) * t[:, None]
        power = torch.fft.rfft(x, dim=1)[:, 1:].abs().square()
        e = bands @ power
        return e / e.sum(1, keepdim=True).clamp_min(1e-10)

    def forward(self, x):
        b, _, c = x.shape
        dx = x.diff(dim=1)
        short = x[:, -self.short :]
        long_power = self.energy(x, self.long_band)
        recent_power = self.energy(short, self.short_band)
        vol = (dx.square().mean(1, keepdim=True) + 1e-8).sqrt()
        near = (dx[:, -self.short :].square().mean(1, keepdim=True) + 1e-8).sqrt()
        fast = (dx[:, -8:].square().mean(1, keepdim=True) + 1e-8).sqrt()
        spread = (x.var(1, keepdim=True, unbiased=False) + 1e-8).sqrt()
        drift = (short.mean(1, keepdim=True) - x.mean(1, keepdim=True)) / spread
        if self.cycles >= 2:
            p = self.period
            cycles = x[:, -self.cycles * p :].reshape(b, self.cycles, p, c)
            centered = cycles - cycles.mean(2, keepdim=True)
            # Include phase timing variability as well as cross-cycle scatter.
            profile = self.smooth @ centered.mean(1)
            second = self.smooth @ centered.square().mean(1)
            var = (second - profile.square()).clamp_min(0) * self.cycles / (self.cycles - 1)
            level = cycles.mean(2).var(1, keepdim=True, unbiased=False)
            prior = (var.index_select(1, self.phase) + 0.25 * level + 1e-8).sqrt()
            shape = profile.index_select(1, self.phase) / spread
        elif self.period:
            prior = (vol * spread).sqrt().expand(-1, len(self.time), -1)
            shape = torch.zeros_like(prior)
        else:
            # Variance of locally uncorrelated increments accumulates with lead time.
            prior = (
                self.diffusion
                * (0.5 * near.square() + 0.25 * (vol.square() + fast.square())).sqrt()
            )
            shape = torch.zeros_like(prior)
        state = torch.stack(
            torch.broadcast_tensors(
                *long_power.split(1, dim=1),
                *(recent_power - long_power).split(1, dim=1),
                (near / vol).log(),
                (fast / vol).log(),
                drift,
                (prior / spread).log(),
                shape,
                self.time
            ),
            -1,
        ).clamp(-4, 4)
        gate, offset = self.net(state).unbind(-1)
        bias = -1.5 if self.period else 0.0
        return prior, (gate + bias).sigmoid(), 0.7 * offset.tanh()

    @staticmethod
    def log_adjustment(scale, params):
        prior, weight, offset = params
        return (weight * (prior / scale.clamp_min(1e-6)).log().clamp(-1.0, 1.5) + offset).clamp(
            -0.7, 1.2
        )

    def cycle_variance(self, x):
        """Between-cycle uncertainty with complete non-overlapping historical forecasts."""
        p, h = self.period, len(self.time)
        if self.cycles < 2 or p < h:
            return None
        history = x[:, -self.cycles * p :].unflatten(1, (self.cycles, p))
        differences = history.diff(dim=1)
        # For independent seasonal replicas, Var(X1-X2) = 2 Var(X).
        return 0.5 * (self.smooth[:h] @ differences.square().mean(1))


class SpecVAEPlus(nn.Module):
    """Trainable model. Use Predictor for the final validation-selected distribution."""

    def __init__(self, cfg: ModelConfig, period: int, prior=None):
        super().__init__()
        if cfg.seq_len < 8 or cfg.pred_len < 2 or cfg.n_vars < 1:
            raise ValueError("Expected at least 8 history steps, 2 forecast steps and 1 channel")
        self.cfg = cfg
        self.backbone = ForecastBackbone(cfg)
        h, c = cfg.pred_len, cfg.n_vars
        # Eight coefficients per series, independent of the individual forecast origin.
        f = torch.arange(h + 1).float().log1p() / math.log1p(h)
        centers = torch.linspace(0, 1, 8)
        self.register_buffer("basis", (-60 * (f[:, None] - centers).square()).softmax(-1))
        self.register_buffer("reference", torch.ones(h + 1, c) if prior is None else prior["power"])
        self.register_buffer("chol", torch.eye(c) if prior is None else prior["chol"])
        self.correction = nn.Parameter(torch.zeros(8, c))

        self.adapter = AdaptiveContinuation(cfg, period)
        self.volatility = SpectralScale(cfg, period)
        self.disabled = False

    def power(self):
        log_adjustment = self.basis @ (2 * self.correction.tanh())
        return unit_power(self.reference * log_adjustment.exp(), 2 * self.cfg.pred_len)

    @contextmanager
    def _prediction_mode(self):
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            yield
        finally:
            for module, training in modes:
                module.training = training

    def color(self, white):
        h = self.cfg.pred_len
        f = torch.fft.rfft(white @ self.chol.T, dim=1)
        return torch.fft.irfft(f * self.power().sqrt(), n=2 * h, dim=1)[:, :h]

    @staticmethod
    def combine(mu, sd, white, correlated, adapt):
        pred, spread, gm, gs = adapt
        loc = torch.lerp(mu, pred, gm)
        scale = torch.lerp(sd, spread, gs)
        # Independent innovation streams keep unit variance at every gate value.
        noise = (1 - gs.square()).clamp_min(0).sqrt() * white + gs * correlated
        return loc, scale, loc + scale * noise

    def _draw(self, x, n):
        with self._prediction_mode():
            core = self.backbone
            b, h, c = len(x), self.cfg.pred_len, self.cfg.n_vars
            m, v, _, _ = core.encode(x)

            def rep(z):
                return z.repeat_interleave(n, dim=0)

            latent = []
            for a, q in zip(m, v):
                std = rep((0.5 * q).exp())
                latent.append(rep(a) + torch.randn_like(std) * std)
            states = core._apply_cross_band_attention(latent)
            old = core.revin.mean, core.revin.stdev
            core.revin.mean, core.revin.stdev = map(rep, old)
            try:
                _, mu, _, sd, *_ = core.decode(states)
            finally:
                core.revin.mean, core.revin.stdev = old
            white = torch.randn(b * n, 2 * h, c, device=x.device, dtype=x.dtype)

            def view(z):
                return z.reshape(b, n, h, c)

            mu, sd, eps = view(mu), view(sd), view(white[:, :h])
            if self.disabled:
                return dict(samples=mu + sd * eps, location=mu, scale=sd)
            adapt = [z[:, None] for z in self.adapter(x)]
            color = view(self.color(torch.randn_like(white)))
            loc, scale, samples = self.combine(mu, sd, eps, color, adapt)
            return dict(
                samples=samples,
                location=loc,
                scale=scale,
                base_samples=mu + sd * eps,
                mean_gate=adapt[2][:, 0],
                scale_gate=adapt[3][:, 0],
            )

    def forward(self, x, y):
        """Return the training loss and its components for a history and target."""
        return self.objective(x, y)

    def objective(self, x, y):
        # Detach each auxiliary target so the backbone retains its original objective.
        _, mu, _, sd, means, logvars, signals, rec, _, rsd, _ = self.backbone(x)
        core = self.backbone
        base = (
            core.band_nll_loss(signals, rec, rsd)
            + core.gaussian_nll_sigma(y, mu, sd)
            + 0.001 * core.kl_divergence(means, logvars)
        )
        pred, spread, gm, gs = self.adapter(x)
        loc = torch.lerp(mu.detach(), pred, gm)
        scale = torch.lerp(sd.detach(), spread, gs).clamp_min(1e-6)
        score = gaussian_crps(loc, scale, y).mean()
        b, h, c = y.shape
        white = torch.randn(2 * b, 2 * h, c, device=x.device, dtype=x.dtype)
        colored = self.color(white).reshape(b, 2, h, c)
        gate = gs.detach()[:, None]
        noise = (1 - gate.square()).clamp_min(0).sqrt() * torch.randn_like(colored) + gate * colored
        ms = multiscale(loc.detach()[:, None] + scale.detach()[:, None] * noise, y)
        # The conditional scale loss trains only the new head. Normalize by a
        # history statistic so high-variance channels cannot dominate the CRPS.
        center, ref = loc.detach(), scale.detach()
        log_ratio = self.volatility.log_adjustment(ref, self.volatility(x))
        sigma = ref * log_ratio.exp()
        norm = (x.var(1, keepdim=True, unbiased=False) + 1e-4).sqrt()
        risk = gaussian_crps(center, sigma, y) / norm
        reserve = self.volatility.cycle_variance(x)
        if reserve is not None:
            predictive = (sigma.square() + reserve).sqrt()
            risk = 0.5 * (risk + gaussian_crps(center, predictive, y) / norm)
        # Robust logarithmic score, Student-t kernel with 8 degrees of freedom.
        robust = log_ratio + 4.5 * torch.log1p(((y - center) / sigma).square() / 8.0)
        hetero = (risk + 0.15 * robust + 0.015 * log_ratio.square()).mean()
        return dict(
            total=base + score + 0.5 * ms + hetero, base=base, crps=score, ms=ms, hetero=hetero
        )

    @torch.no_grad()
    def generate(self, x, n):
        """Draw pre-calibration paths and matching conditional moments for selection."""
        out = self._draw(x, n)
        if self.disabled:
            return out
        params = [a[:, None] for a in self.volatility(x)]
        d = self.volatility.log_adjustment(out["scale"], params)
        factor = d.exp()
        center = out["location"]
        out["old_scale"] = out["scale"]
        out["samples"] = center + (out["samples"] - center) * factor
        out["scale"] = out["scale"] * factor
        reserve = self.volatility.cycle_variance(x)
        if reserve is not None:
            enlarged = (out["scale"].square() + reserve[:, None]).sqrt()
            out["samples"] = center + (out["samples"] - center) * (enlarged / out["scale"])
            out["scale"] = enlarged
        return out
