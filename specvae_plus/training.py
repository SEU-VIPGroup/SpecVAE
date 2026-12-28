"""Joint training with isolated gradients and validation-only model selection."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import Scores
from .model import SpecVAEPlus
from .selection import calibrate
from .spectral import innovation_prior, recover_period


def overlap_add(block, x, return_masks=False):
    """Centered STFT with explicit 50% overlap-add to avoid istft's host NOLA check."""
    b, t, c = x.shape
    n, hop = block.n_fft, block.hop_length
    if n != 2 * hop or t % hop:
        raise ValueError("Expected complete 50%-overlap frames")
    window = block.window()
    seq = F.pad(x.transpose(1, 2), (hop, hop), mode="reflect")
    spec = torch.fft.rfft(seq.unfold(-1, n, hop) * window, dim=-1)
    masks = block.frequency_masks()
    norm = window[:hop].square() + window[hop:].square()
    bands = []
    for m in masks.unbind():
        frames = torch.fft.irfft(spec * m, n=n, dim=-1) * window
        signal = (frames[..., :-1, hop:] + frames[..., 1:, :hop]) / norm
        bands.append(signal.reshape(b, c, t).transpose(1, 2))
    return (bands, masks) if return_masks else bands


def band_loss(core, targets, locations, scales, reduction="mean"):
    # CUDA graph equivalent of band_nll_loss, avoiding a host scalar transfer.
    return sum(
        core.gaussian_nll_sigma(t, m, s, reduction) for t, m, s in zip(targets, locations, scales)
    )


def kl_loss(core, means, logvars):
    return sum(
        (-0.5 * (1 + v - m.square() - v.exp()).sum(-1)).mean() for m, v in zip(means, logvars)
    )


def normalized_power(net):
    h = net.cfg.pred_len
    weights = net.reference.new_full((h + 1, 1), 2.0)
    weights[:1].fill_(1.0)
    weights[-1:].fill_(1.0)
    power = net.reference * (net.basis @ (2 * net.correction.tanh())).exp()
    return power / ((power * weights).sum(0, keepdim=True) / (2 * h)).clamp_min(1.0e-12)


class Step:
    """Replay the same Adam update for complete batches. Partial batches use eager execution."""

    def __init__(self, net, opt, size, graph):
        self.net, self.opt, self.size = net, opt, size
        self.graph = None
        self.use_graph = graph
        self.count = 0

    def update(self, z):
        self.opt.zero_grad(set_to_none=True)
        length = self.net.cfg.seq_len
        loss = self.net(z[:, :length], z[:, length:])["total"]
        loss.backward()
        for group in self.opt.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 5.0)
        self.opt.step()
        return loss.detach()

    def __call__(self, z):
        if len(z) != self.size or not self.use_graph:
            return self.update(z)
        self.count += 1
        if self.count <= 4:
            return self.update(z)
        if self.graph is None:
            self.storage = torch.empty_like(z)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.update(self.storage)
        self.storage.copy_(z)
        self.graph.replay()
        return self.output


def _make_step(net, lr, batch_size, graph):
    cuda = net.correction.is_cuda
    if graph:
        # Graph capture precludes the host-side checks inside torch.istft.
        block = net.backbone.spectral_decomp
        block.forward = overlap_add.__get__(block)
        net.backbone.band_nll_loss = band_loss.__get__(net.backbone)
        net.backbone.kl_divergence = kl_loss.__get__(net.backbone)
        net.power = normalized_power.__get__(net)
    groups = [
        (net.backbone.parameters(), lr),
        ([net.correction], 0.002),
        (net.adapter.parameters(), 0.005),
        (net.volatility.parameters(), 0.002),
    ]
    opt = torch.optim.Adam(
        [dict(params=p, lr=net.correction.new_tensor(rate), peak=rate) for p, rate in groups],
        weight_decay=1e-5,
        fused=cuda,
        capturable=cuda,
    )
    return Step(net, opt, batch_size, graph)


def _fit_epoch(step, windows, epoch, epochs, seed):
    step.net.train()
    torch.manual_seed(10000 * seed + epoch)
    indices = torch.randperm(len(windows), device=windows.device)
    for group in step.opt.param_groups:
        group["lr"].fill_(group["peak"] * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs)))
    total = windows.new_zeros(())
    for ids in indices.split(step.size):
        total.add_(step(windows.index_select(0, ids)), alpha=len(ids))
    value = total.item() / len(indices)
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
    return value


@torch.no_grad()
def _validate(net, val, seed):
    """Compare both candidates using the same latent and white-noise draws."""
    torch.manual_seed(200000 + seed)
    net.eval()
    main, base = Scores(), Scores()
    length = net.cfg.seq_len
    for z in val.split(2 if val.size(2) > 150 else 8):
        x, y = z[:, :length], z[:, length:]
        paths, raw = [], []
        for _ in range(5):
            out = net.generate(x, 20)
            paths.append(out["samples"])
            raw.append(out["base_samples"])
        main.add(torch.cat(paths, 1), y)
        base.add(torch.cat(raw, 1), y)
    return main.result()["CRPS"], base.result()["CRPS"]


def fit(
    cfg,
    train,
    val,
    *,
    lr,
    batch_size,
    seed=1,
    epochs=10,
    device="cpu",
    use_graph=False,
    mean=None,
    std=None,
):
    """Fit on an array [T,C] and select on [origins,L+H,C]. Return predictor and log."""
    device = torch.device(device)
    if epochs < 1 or batch_size < 1 or len(val) < 1:
        raise ValueError("Expected positive epochs, batch size and validation window count")
    train = np.asarray(train, dtype=np.float32)
    if train.ndim != 2 or train.shape[1] != cfg.n_vars:
        raise ValueError("Training data must have shape [time, channels]")
    if val.ndim != 3 or val.shape[1:] != (cfg.seq_len + cfg.pred_len, cfg.n_vars):
        raise ValueError("Validation windows must contain the history followed by the target")
    if (mean is None) != (std is None):
        raise ValueError("Provide both training mean and standard deviation or neither")
    torch.manual_seed(seed)
    period = recover_period(train, cfg.seq_len)
    net = SpecVAEPlus(cfg, period, innovation_prior(train, cfg, period)).to(device)
    series = torch.as_tensor(train, device=device)
    val = torch.as_tensor(val, device=device, dtype=torch.float32)
    windows = series.unfold(0, cfg.seq_len + cfg.pred_len, 1).transpose(1, 2)
    graph = use_graph and device.type == "cuda"
    step = _make_step(net, lr, batch_size, graph)
    best = math.inf
    history = []
    for epoch in range(1, epochs + 1):
        loss = _fit_epoch(step, windows, epoch, epochs, seed)
        main, base = _validate(net, val, seed)
        history.append(dict(epoch=epoch, loss=loss, val_crps=main, backbone_crps=base))
        print(
            f"epoch {epoch}/{epochs}  loss {loss:.5g}  validation CRPS {main:.6f}  backbone {base:.6f}",
            flush=True,
        )
        if min(main, base) < best:
            best = min(main, base)
            selected = epoch
            disabled = base <= main
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    del step, net
    # Restore the standard backbone for calibration and deployment.
    core = SpecVAEPlus(cfg, period)
    core.load_state_dict(weights)
    core.disabled = disabled
    scaler = {
        k: torch.as_tensor(v, device=device, dtype=torch.float32)
        for k, v in (("mean", mean), ("std", std))
        if v is not None
    }
    predictor = calibrate(core.to(device), series, val, seed, **scaler)
    return predictor, dict(
        epoch=selected,
        history=history,
        period=period,
        fallback=disabled,
        policy=predictor.policy,
        rank_calibration=predictor.ranks is not None,
    )


@torch.no_grad()
def evaluate(predictor, test, seed):
    torch.manual_seed(300000 + seed)
    test = torch.as_tensor(test, device=predictor.mean.device)
    length = predictor.core.cfg.seq_len
    scores = Scores()
    for z in test.split(2 if test.size(2) > 150 else 8):
        scores.add(predictor.sample(z[:, :length], 100), z[:, length:])
    return scores.result()
