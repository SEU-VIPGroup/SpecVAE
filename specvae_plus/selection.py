"""Fit residual maps on training windows and select them on held-out validation windows."""

from statistics import mean, stdev

import torch

from .calibration import (
    ResidualMap,
    corrected,
    floor_mask,
    moments,
    normal_grid,
    phase_scale,
    stages,
    transport,
)
from .metrics import Scores
from .predictor import Predictor
from .ranks import crossfit


def accept_map(base, mapped, gains, qgains):
    """Require two global improvements and paired window support for at least one."""
    if len(gains) != len(qgains):
        raise ValueError("Mismatched validation windows")
    return (
        len(gains) >= 3
        and mapped["QICE_pct"] < base["QICE_pct"]
        and mapped["CRPS"] < base["CRPS"]
        and any(mean(v) > stdev(v) / len(v) ** 0.5 for v in (gains, qgains))
    )


def policy(kind, phase=0.0, weight=0.0, factor=1.0):
    return dict(kind=kind, phase=phase, weight=weight, factor=factor)


def options(p, h, nval, boundary, context):
    grid = [policy("identity")]
    if nval < 3 or h <= p:
        return grid
    # A single cycle cannot independently support a continuous phase variance estimate.
    if boundary:
        grid.append(policy("unadjusted"))
        for weight in (0.5, 0.75, 1.0):
            grid.append(policy("joint", weight=weight))
    elif 0 < p <= context // 2:
        for v in (0.0, 0.25):
            if v:
                grid.append(policy("scale", phase=v))
            for weight in (0.5, 1.0):
                for k in (1.0, 1.15):
                    grid.append(policy("scale", v, weight, k))
    return grid


def select(rows):
    ref = rows[0]
    # Select the boundary map on CRPS first. The cross-fitted rank curve then
    # targets calibration under the unadjusted validation CRPS budget.
    unadjusted = next((v for v in rows if v["config"]["kind"] == "unadjusted"), None)
    if unadjusted is not None and len(rows) > 1:
        return min(
            [unadjusted] + [r for r in rows if r["config"]["kind"] == "joint"],
            key=lambda v: v["CRPS"],
        )["config"]
    if len(rows) == 1 or ref["QICE_pct"] <= 1.0:
        return ref["config"]
    eligible = [ref]
    for row in rows[1:]:
        if row["QICE_pct"] >= ref["QICE_pct"] or row["CRPS"] > ref["CRPS"]:
            continue
        g = [u - v for u, v in zip(ref["window_qice"], row["window_qice"])]
        if mean(g) > 0:
            eligible.append(row)
    best = min(v["CRPS"] for v in eligible)
    return min(
        (v for v in eligible if v["CRPS"] <= best * 1.005), key=lambda v: (v["QICE_pct"], v["CRPS"])
    )["config"]


def fit_map(center, width, y, kind, lower):
    if kind == "scale":
        return ResidualMap.fit(center, width, y)
    # Conditional quartiles of distance to the boundary within width quartiles.
    cuts = width.new_tensor([0.25, 0.50, 0.75])
    coarse = width.flatten().quantile(cuts)
    gap = ((center - lower) / width).flatten()
    first = torch.bucketize(width.flatten().contiguous(), coarse)
    fine = []
    groups = 4 * first
    for i in range(4):
        idx = first == i
        values = gap[idx]
        bounds = (values if values.numel() >= 128 else gap).quantile(cuts)
        fine.append(bounds)
        groups[idx] += torch.bucketize(values, bounds)
    errors = ((y - center) / width).flatten()
    probs, normal = normal_grid(center.device, center.dtype)
    edges = torch.arange(15, device=width.device, dtype=width.dtype) + 0.5
    rows = []
    for i in range(16):
        a = errors[groups == i]
        q = (a if a.numel() >= 128 else errors).quantile(probs)
        rows.append(normal + 0.95 * (q - normal).clamp(-1.5, 1.5))
    table = ResidualMap(edges, torch.stack(rows))
    table.register_buffer("coarse", coarse)
    table.register_buffer("fine", torch.stack(fine))
    return table


def _fit_tables(core, train, seed, grid):
    """Use up to 64 uniformly spaced origins and share their latent draws across maps."""
    keys = sorted({(c["kind"], c["phase"]) for c in grid if c["weight"]})
    if not keys:
        return {}
    length = core.cfg.seq_len
    views = train.unfold(0, length + core.cfg.pred_len, 1).transpose(1, 2)
    indices = (
        torch.linspace(0, len(views) - 1, min(len(views), 64), device=train.device).round().long()
    )
    torch.manual_seed(400000 + seed)
    pool = []
    boundary = any(kind == "joint" for kind, _ in keys)
    for ids in indices.split(2 if train.size(1) > 150 else 8):
        z = views.index_select(0, ids)
        x = z[:, :length]
        state = stages(core, x, 16)
        record = [state["center"], state["std"], z[:, length:]]
        if boundary:
            record.extend(moments(state["mu"], state["sd"]))
        elif any(v for _, v in keys):
            record.append(phase_scale(x, state["std"], core.adapter.period, 0.25))
        pool.append(torch.stack(record))
    centers, widths, targets, *extra = torch.cat(pool, 1).unbind()
    tables = {
        (kind, v): fit_map(centers, extra[0] if v else widths, targets, kind, train.amin(0))
        for kind, v in keys
    }
    if boundary:
        table = ResidualMap.fit(*extra, targets)
        table.register_buffer("atoms", floor_mask(train))
        tables["unadjusted", 0.0] = table
    return tables


class _Validation:
    """Track pooled and paired per-window scores for one candidate."""

    def __init__(self):
        self.scores = Scores()
        self.windows = []

    def add(self, paths, y):
        self.scores.add(paths, y)
        for path, target in zip(paths, y):
            score = Scores()
            score.add(path[None], target[None])
            self.windows.append(score.result())

    def row(self, config):
        return dict(
            config=config, window_qice=[w["QICE_pct"] for w in self.windows], **self.scores.result()
        )


@torch.no_grad()
def calibrate(core, train, val, seed, **scaler):
    """Return the selected predictor. Test targets are never passed to this function."""
    core.eval()
    p, length, h = core.adapter.period, core.cfg.seq_len, core.cfg.pred_len
    lower = train.amin(0)
    if core.disabled:
        return Predictor(core, policy("backbone"), lower, **scaler).eval()
    boundary = floor_mask(train).float().mean().item() >= 0.5
    grid = options(p, h, len(val), boundary, length)
    if len(grid) == 1:
        return Predictor(core, grid[0], lower, **scaler).eval()

    tables = _fit_tables(core, train, seed, grid)
    scores = [_Validation() for _ in grid]
    raw = _Validation()
    candidates = {}
    torch.manual_seed(200000 + seed)
    for z in val.split(2 if val.size(2) > 150 else 8):
        x, y = z[:, :length], z[:, length:]
        state = stages(core, x, 100)
        for cfg, metric in zip(grid, scores):
            table = tables.get((cfg["kind"], cfg["phase"]))
            if cfg["kind"] == "unadjusted":
                raw.add(state["raw"], y)
                paths = transport(state["raw"], state["mu"], state["sd"], table)
            else:
                paths = corrected(x, state, p, cfg, table, lower)
            metric.add(paths, y)
            if cfg["kind"] == "joint":
                candidates.setdefault(cfg["weight"], []).append(paths)

    # Boundary channels also have a candidate without the contraction guard.
    # Only retain its residual map if paired scores support it.
    if boundary:
        idx = grid.index(policy("unadjusted"))
        mapped = scores[idx]
        gains = [
            [a[k] - b[k] for a, b in zip(raw.windows, mapped.windows)] for k in ("CRPS", "QICE_pct")
        ]
        if not accept_map(raw.scores.result(), mapped.scores.result(), *gains):
            scores[idx] = raw
            del tables["unadjusted", 0.0]
    choice = select([s.row(c) for s, c in zip(scores, grid)])
    knots = None
    if choice["kind"] == "joint":
        paths = torch.cat(candidates[choice["weight"]])
        _, knots = crossfit(paths, val[:, length:], scores[idx].scores.result()["CRPS"])
    table = tables.get((choice["kind"], choice["phase"]))
    return Predictor(core, choice, lower, table, knots, **scaler).eval()
