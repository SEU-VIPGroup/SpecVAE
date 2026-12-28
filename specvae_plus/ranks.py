"""Cross-fit a monotone probability correction for series with frequent boundary values."""

import torch
from .metrics import Scores


def pit(paths, y):
    z = paths.sort(1).values
    i = (z < y[:, None]).sum(1).sub(1).clamp(0, paths.size(1) - 2)
    a = z.gather(1, i[:, None]).squeeze(1)
    b = z.gather(1, i[:, None] + 1).squeeze(1)
    f = ((y - a) / (b - a).clamp_min(1.0e-10)).clamp(0, 1)
    return (i + f) / (paths.size(1) - 1)


def curve(values, weight):
    q = torch.linspace(0, 1, 101, device=values.device, dtype=values.dtype)
    fitted = torch.quantile(values.flatten(), q)
    fitted[0], fitted[-1] = 0.0, 1.0
    return torch.lerp(q, fitted, weight)


def remap(paths, knots):
    if knots is None or paths.size(1) < 2:
        return paths
    n = paths.size(1)
    grid = torch.linspace(0, len(knots) - 1, n, device=paths.device, dtype=paths.dtype)
    idx = grid.long().clamp_max(len(knots) - 2)
    pos = (n - 1) * torch.lerp(knots[idx], knots[idx + 1], grid - idx)
    lo = pos.long().clamp(0, n - 2)
    ordered, perm = paths.sort(dim=1)
    q = torch.lerp(ordered[:, lo], ordered[:, lo + 1], (pos - lo)[None, :, None, None])
    return torch.empty_like(paths).scatter_(1, perm, q)


def choose(rows, parent_crps):
    ok = [v for v in rows if v["CRPS"] <= parent_crps]
    if not ok:
        return 0.0
    return min(ok, key=lambda v: (v["QICE_pct"], v["CRPS"], v["weight"]))["weight"]


def crossfit(paths, targets, parent_crps):
    if len(targets) < 3:
        raise ValueError("Need three validation windows")
    vals = pit(paths, targets)
    scores = {w: Scores() for w in (0.0, 0.5, 0.95)}
    scores[0.0].add(paths, targets)
    for i in range(len(vals)):
        others = torch.cat([vals[:i], vals[i + 1 :]], 0)
        for w in (0.5, 0.95):
            recal = remap(paths[i : i + 1], curve(others, w))
            scores[w].add(recal, targets[i : i + 1])
    rows = [dict(weight=k, **s.result()) for k, s in scores.items()]
    w = choose(rows, parent_crps)
    return rows, curve(vals, w) if w else None
