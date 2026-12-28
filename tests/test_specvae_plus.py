"""CPU regression tests for the standalone forecaster. No downloads or checkpoints required."""

import numpy as np
import pytest
import torch

from specvae_plus import ModelConfig, Predictor, SpecVAEPlus
from specvae_plus.calibration import asymmetric, evidence, normal_grid
from specvae_plus.data import split_series
from specvae_plus.metrics import Scores
from specvae_plus.ranks import remap
from specvae_plus.selection import calibrate, fit_map, options, policy
from specvae_plus.spectral import frequency_weights, innovation_prior, recover_period
from specvae_plus.training import evaluate, fit, overlap_add


@pytest.fixture
def cfg():
    torch.manual_seed(11)
    return ModelConfig(
        seq_len=32,
        pred_len=12,
        n_vars=2,
        patch_len=8,
        dynamic_dim=8,
        hidden_dim=16,
        vol_hidden_dim=12,
        cross_attn_dk=4,
    )


def test_ili_training_scaler_and_forecast_origins():
    values = np.arange(1, 967, dtype=float)[:, None].repeat(7, axis=1)
    splits = split_series(values, "ILI")
    assert len(splits.train) == 676
    np.testing.assert_allclose(splits.mean, 338.5)
    assert splits.val.shape == splits.test.shape == (1, 204, 7)
    for block, start in [(splits.val, 677), (splits.test, 774)]:
        y = block[0, 168:, 0] * splits.std[0] + splits.mean[0]
        np.testing.assert_allclose(y, np.arange(start, start + 36), atol=1e-4)


def test_period_and_unit_variance(cfg):
    raw = np.sin(np.arange(160)[:, None] * np.pi / 4).astype("f").repeat(2, axis=1)
    assert recover_period(raw, cfg.seq_len) == 8
    assert recover_period(np.zeros_like(raw), cfg.seq_len) == 0
    prior = innovation_prior(raw, cfg, 8)
    model = SpecVAEPlus(cfg, 8, prior)
    with torch.no_grad():
        model.correction.normal_()
    weights = frequency_weights(2 * cfg.pred_len, model.reference)
    var = (weights[:, None] * model.power()).sum(0) / (2 * cfg.pred_len)
    torch.testing.assert_close(var, torch.ones(2))
    torch.testing.assert_close(model.chol.square().sum(1), torch.ones(2))


def test_auxiliary_gradient_isolation(cfg):
    model = SpecVAEPlus(cfg, 8)
    x, y = torch.randn(2, 32, 2), torch.randn(2, 12, 2)
    loss = model(x, y)
    assert torch.isfinite(loss["total"])
    for key, group in [
        ("base", "backbone"),
        ("crps", "adapter"),
        ("ms", "correction"),
        ("hetero", "volatility"),
    ]:
        model.zero_grad(set_to_none=True)
        loss[key].backward(retain_graph=True)
        active = {k.split(".")[0] for k, p in model.named_parameters() if p.grad is not None}
        assert active == {group}
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_cuda_overlap_add_matches_standard_stft(cfg):
    block = SpecVAEPlus(cfg, 8).backbone.spectral_decomp
    x = torch.randn(2, 32, 2)
    standard = block(x)
    fast = overlap_add(block, x)
    for a, b in zip(standard, fast):
        torch.testing.assert_close(a, b)
    for bands in (standard, fast):
        loss = sum(t.square().mean() for t in bands)
        grads = torch.autograd.grad(loss, tuple(block.parameters()))
        if bands is standard:
            expected = grads
        else:
            torch.testing.assert_close(grads, expected)


def test_guard_limits_only_contraction():
    x = torch.randn(1, 8, 2).repeat(1, 4, 1)
    trust = evidence(x, 8)
    ref = torch.ones(1, 2, 12, 2)
    torch.testing.assert_close(asymmetric(ref * 0.5, ref, None, trust), ref)
    torch.testing.assert_close(asymmetric(ref * 2, ref, None, trust), ref * 2)
    torch.testing.assert_close(evidence(x, 0), torch.ones_like(trust))


def test_validation_can_restore_original_sampler(cfg):
    core = SpecVAEPlus(cfg, 8).eval()
    core.disabled = True
    predictor = calibrate(core, torch.randn(72, 2), torch.randn(2, 44, 2), 1)
    x = torch.randn(2, 32, 2)
    torch.manual_seed(23)
    paths = predictor.sample(x, 3)
    torch.manual_seed(23)
    assert torch.equal(paths, core.backbone.sample(x, 3))
    assert len(options(52, 36, 1, False, 168)) == 1
    assert len(options(24, 192, 8, False, 168)) == 10
    assert len(options(144, 192, 15, True, 168)) == 5


def test_calibrated_checkpoint_and_rank_order(cfg, tmp_path):
    core = SpecVAEPlus(cfg, 8).eval()
    lower = torch.zeros(2)
    mu = torch.randn(20, 12, 2)
    width = torch.rand_like(mu) + 0.1
    table = fit_map(mu, width, mu + torch.randn_like(mu), "joint", lower)
    _, normal = normal_grid(mu.device, mu.dtype)
    assert table.knots.shape == (16, len(normal))
    assert (table.knots.diff() > 0).all()
    ranks = torch.linspace(0, 1, 101).square()
    predictor = Predictor(
        core,
        policy("joint", weight=0.75),
        lower,
        table,
        ranks,
        mean=torch.ones(2),
        std=torch.full((2,), 2.0),
    )
    path = tmp_path / "model.pt"
    predictor.save(path)
    loaded = Predictor.load(path)
    x = torch.randn(1, 32, 2)
    torch.manual_seed(6)
    paths = loaded.predict(x * 2 + 1, 23)
    torch.manual_seed(6)
    expected = predictor.sample(((x * 2 + 1) - 1) / 2, 23) * 2 + 1
    assert paths.shape == (1, 23, 12, 2)
    assert torch.equal(paths, expected)
    assert torch.equal(paths.argsort(1), remap(paths, ranks).argsort(1))


def test_metrics_use_empirical_ensemble():
    draws = torch.arange(100, dtype=torch.float32).reshape(1, 100, 1, 1)
    scores = Scores()
    scores.add(draws, torch.tensor([[[49.5]]]))
    result = scores.result()
    assert result["CRPS"] == pytest.approx(
        25.0 - 0.5 * (draws - draws.transpose(0, 1)).abs().mean().item()
    )
    assert result["QICE_pct"] == pytest.approx(18.0)
    assert result["MAE"] == result["MSE"] == 0.0


@pytest.mark.parametrize("boundary", [False, True])
def test_fit_calibration_grid(cfg, boundary):
    train = torch.randn(110, 2)
    val = torch.randn(4, 44, 2)
    if boundary:
        train, val = train.relu(), val.relu()
    predictor = calibrate(SpecVAEPlus(cfg, 8), train, val, 1)
    paths = predictor.sample(val[:, :32], 7)
    assert paths.shape == (4, 7, 12, 2)
    assert torch.isfinite(paths).all()


def test_training_and_reloading(cfg, tmp_path):
    raw = np.random.default_rng(1).normal(size=(60, 2)).astype("f")
    val = np.random.default_rng(2).normal(size=(1, 44, 2)).astype("f")
    test = np.random.default_rng(3).normal(size=(1, 44, 2)).astype("f")
    model, report = fit(cfg, raw, val, lr=1e-4, batch_size=8, epochs=1)
    assert report["epoch"] == 1
    model.save(tmp_path / "predictor.pt", dataset="tiny")
    restored = Predictor.load(tmp_path / "predictor.pt")
    assert evaluate(model, test, 1) == evaluate(restored, test, 1)
