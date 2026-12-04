import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method"))

try:
    from probts.model.nn.prob.k2VAE.SpecVAE_nn import SpecVAE
except ModuleNotFoundError as exc:
    SpecVAE = None
    IMPORT_ERROR = exc


def require_host_framework():
    if SpecVAE is None:
        raise unittest.SkipTest(f"host ProbTS/K2VAE dependency is unavailable: {IMPORT_ERROR}")


class DummyConfig:
    seq_len = 32
    pred_len = 16
    patch_len = 16
    dynamic_dim = 8
    hidden_layers = 2
    hidden_dim = 16
    n_vars = 2
    n_bands = 3
    cross_attn_dk = 4
    vol_hidden_dim = 12
    alpha_init = 0.1
    dropout = 0.0
    mask_temperature = 1.0


def test_spectral_masks_form_partition_of_unity():
    require_host_framework()
    model = SpecVAE(DummyConfig())

    masks = model.frequency_masks()

    assert masks.shape == (DummyConfig.n_bands, DummyConfig.seq_len // 8 + 1)
    assert torch.allclose(masks.sum(dim=0), torch.ones(masks.shape[1]), atol=1e-6)
    assert torch.isfinite(masks).all()


def test_forward_outputs_are_finite_and_match_shapes():
    require_host_framework()
    torch.manual_seed(0)
    model = SpecVAE(DummyConfig())
    x = torch.randn(4, DummyConfig.seq_len, DummyConfig.n_vars)

    (
        x_mu,
        y_mu,
        x_sigma,
        y_sigma,
        band_mu_z,
        band_logvar_z,
        band_signals,
        band_x_mu,
        band_y_mu,
        band_x_sigma,
        band_y_sigma,
    ) = model(x)

    assert x_mu.shape == x.shape
    assert y_mu.shape == (4, DummyConfig.pred_len, DummyConfig.n_vars)
    assert x_sigma.shape == x.shape
    assert y_sigma.shape == (4, DummyConfig.pred_len, DummyConfig.n_vars)
    assert len(band_mu_z) == DummyConfig.n_bands
    assert len(band_logvar_z) == DummyConfig.n_bands
    assert len(band_signals) == DummyConfig.n_bands
    assert len(band_x_mu) == DummyConfig.n_bands
    assert len(band_y_mu) == DummyConfig.n_bands
    assert len(band_x_sigma) == DummyConfig.n_bands
    assert len(band_y_sigma) == DummyConfig.n_bands
    assert model.last_future_uncertainty_map.shape == (
        4,
        DummyConfig.seq_len // 8 + 1,
        DummyConfig.pred_len,
        DummyConfig.n_vars,
    )
    assert torch.isfinite(y_mu).all()
    assert torch.isfinite(y_sigma).all()
    assert torch.isfinite(model.last_future_uncertainty_map).all()
    assert (y_sigma > 0).all()


def test_sampling_returns_probts_forecast_shape():
    require_host_framework()
    torch.manual_seed(0)
    model = SpecVAE(DummyConfig())
    x = torch.randn(2, DummyConfig.seq_len, DummyConfig.n_vars)

    samples = model.sample(x, num_samples=5)

    assert samples.shape == (2, 5, DummyConfig.pred_len, DummyConfig.n_vars)
    assert torch.isfinite(samples).all()
