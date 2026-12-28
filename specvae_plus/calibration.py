"""Phase uncertainty and scale-conditional quantile transport for frozen core draws."""

import torch
from torch import nn


def phase_scale(history, std, period, weight):
    """Inflate uncertainty when past cycles disagree at the predicted phase."""
    if not weight:
        return std
    b, l, c = history.shape
    if period <= 0 or l // period < 2:
        raise ValueError("The phase prior needs two complete cycles")
    k = l // period
    cycles = history[:, -k * period :].reshape(b, k, period, c)
    var = (cycles - cycles.mean(2, keepdim=True)).var(1, unbiased=True)
    t = torch.arange(period, device=history.device)
    delta = (t[:, None] - t).abs()
    dist = torch.minimum(delta, period - delta).to(history.dtype)
    kernel = (-0.5 * (dist / (period / 24)).square()).softmax(1)
    ids = torch.arange(std.size(1), device=history.device) % period
    prior = (kernel @ var).index_select(1, ids)
    return (std.square() + weight * prior).sqrt()


def moments(locations, scales):
    return (
        locations.mean(1),
        (locations.var(1, unbiased=False) + scales.square().mean(1)).clamp_min(1.0e-10).sqrt(),
    )


def normal_grid(device, dtype):
    probs = torch.arange(1, 40, device=device, dtype=dtype) / 40
    return probs, torch.special.ndtri(probs)


class ResidualMap(nn.Module):
    """A stratified, monotone map on normalized errors. Its inputs exclude future values."""

    def __init__(self, edges, knots):
        super().__init__()
        self.register_buffer("edges", edges)
        self.register_buffer("knots", knots)
        self.register_buffer("grid", normal_grid(knots.device, knots.dtype)[1])

    @classmethod
    def fit(cls, mean, std, target):
        probs, grid = normal_grid(std.device, std.dtype)
        z = ((target - mean) / std).flatten()
        s = std.flatten()
        edges = s.quantile(s.new_tensor([0.25, 0.50, 0.75]))
        strata = torch.bucketize(s.contiguous(), edges)
        pooled = z.quantile(probs)
        rows = []
        for i in range(4):
            v = z[strata == i]
            q = v.quantile(probs) if v.numel() >= 128 else pooled
            # Bound quantile displacement and avoid fitting very flat quantile segments.
            rows.append(grid + 0.95 * (q - grid).clamp(-1.5, 1.5))
        return cls(edges, torch.stack(rows))

    def forward(self, z, std):
        # Linear interpolation in standardized normal coordinates, unit tail slope.
        group = torch.bucketize(std.contiguous(), self.edges)[:, None]
        i = torch.bucketize(z.contiguous(), self.grid).clamp(1, len(self.grid) - 1)
        t = ((z - self.grid[i - 1]) / (self.grid[i] - self.grid[i - 1])).clamp(0.0, 1.0)
        delta = self.knots - self.grid
        return z + torch.lerp(delta[group, i - 1], delta[group, i], t)


def floor_mask(train):
    """Repeated channel minima occupy at least one full QICE decile."""
    return (train == train.amin(0)).float().mean(0) >= 0.1


def preserve_moments(paths, mapped, atoms):
    """Preserve both empirical moments unless the lower boundary has point mass."""
    std, mean0 = torch.std_mean(paths, 1, unbiased=False, keepdim=True)
    new_std, mean1 = torch.std_mean(mapped, 1, unbiased=False, keepdim=True)
    normalized = mean0 + (mapped - mean1) * (std / new_std.clamp_min(1.0e-8))
    normalized = torch.where(new_std > 1.0e-8, normalized, paths)
    return torch.where(atoms, mapped, normalized)


def transport(paths, loc, sd, table):
    center, scale = moments(loc, sd)
    z = (paths - center[:, None]) / scale[:, None]
    mapped = center[:, None] + scale[:, None] * table(z, scale)
    return preserve_moments(paths, mapped, table.atoms)


def evidence(x, period):
    """Fraction of log contraction allowed per history and channel.

    Repeated deterministic harmonics leave little power for estimating the
    innovation variance. Count distinct cycles as additional support.
    """
    b, length, c = x.shape
    n = length // period if period else 0
    if n < 2:
        return x.new_ones(b, 1, c)
    cycles = x[:, -n * period :].unflatten(1, (n, period))
    centered = cycles - cycles.mean(2, keepdim=True)
    fft = torch.fft.rfft(centered, dim=2)[:, :, 1:]
    total = fft.abs().square().mean(1).sum(1, keepdim=True)
    coherent = fft.mean(1).abs().square().sum(1, keepdim=True)
    # Remove the positive 1/n sample coherence of uncorrelated phases.
    rho = ((n * coherent / total.clamp_min(1e-9) - 1) / (n - 1)).clamp(0, 1)
    residual = 1 - rho
    support = (residual / rho.clamp_min(0.01)).clamp_max(1)
    return torch.where(total > 1e-9, support.square() * min(1.0, (n - 2) / 4), 0.0)


def asymmetric(sd, ref, reserve, trust):
    """Attenuate negative log-scale changes. Preserve expansions and cycle variance."""
    lower = ref if reserve is None else torch.hypot(ref, reserve[:, None].sqrt())
    log_contraction = (sd.clamp_min(1e-10) / lower.clamp_min(1e-10)).log()
    gated = lower * (log_contraction * trust[:, None]).exp()
    return torch.where((sd < lower) & (trust[:, None] < 1.0), gated, sd)


def level_update(x, loc, period):
    """Estimate recent changes in level from past aligned, non-overlapping segments."""
    h = loc.size(1)
    if not period or h > period or x.size(1) < 3 * period:
        return torch.zeros_like(loc)
    n = x.size(1) // period
    hist = x[:, -n * period :].unflatten(1, (n, period))
    diffs = hist[:, -1] - hist[:, :-1].mean(1)
    fast, slow = max(2, round(period / 24)), max(3, round(period / 4))
    mean = hist[:, -1, -fast:].mean(1, keepdim=True)
    delta = diffs[:, -fast:].mean(1, keepdim=True)
    slow_delta = diffs[:, -slow:].median(1, keepdim=True).values
    spread = x.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)
    # Dampen conflicting transients and keep persistent phase-level changes.
    trend = ((slow_delta.abs() / spread - 0.5) * 2).clamp(0.0, 1.0)
    shift = delta.lerp(slow_delta, trend)
    gain = 1 + 0.5 * ((loc - mean) / spread).clamp(0.0, 3.0)
    return 0.5 * spread * torch.tanh(shift * gain / spread)


def stages(core, x, count):
    parts = [core.generate(x, min(20, count - i)) for i in range(0, count, 20)]
    raw, mu, sd, ref = (
        torch.cat([p[key] for p in parts], 1)
        for key in ("samples", "location", "scale", "old_scale")
    )
    del parts
    period = core.adapter.period
    reserve = core.volatility.cycle_variance(x)
    trust = evidence(x, period)
    new_sd = asymmetric(sd, ref, reserve, trust)
    center, std = moments(mu, new_sd)
    shift = level_update(x, center, period)
    gated = raw + (raw - mu) * ((new_sd - sd) / sd.clamp_min(1e-10))
    return dict(
        raw=raw, gated=gated, mu=mu, sd=sd, scale=new_sd, center=center, std=std, shift=shift
    )


def key_feature(kind, mu, width, lower, table):
    if kind != "joint":
        return width
    coarse = torch.bucketize(width.contiguous(), table.coarse)
    z = (mu - lower) / width
    fine = (z[..., None] > table.fine[coarse]).sum(-1)
    return (4 * coarse + fine).to(width.dtype)


def corrected(x, state, period, config, table, lower):
    """One monotone transport per target. No cross-trajectory permutation."""
    shifted = state["gated"] + state["shift"][:, None]
    if config["kind"] == "identity":
        return shifted
    m = state["center"] + state["shift"]
    width = phase_scale(x, state["std"], period, config["phase"])
    z = (state["gated"] - state["center"][:, None]) / state["std"][:, None]
    if config["weight"]:
        feature = key_feature(config["kind"], m, width, lower, table)
        z = torch.lerp(z, table(z, feature), config["weight"])
    return m[:, None] + config["factor"] * width[:, None] * z
