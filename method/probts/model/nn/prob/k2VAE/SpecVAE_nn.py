import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from probts.model.nn.prob.k2VAE.RevIN import RevIN
from probts.model.nn.prob.k2VAE.koopman import MLP


class CrossBandAttention(nn.Module):
    """Single-head attention for sharing information across spectral bands."""

    def __init__(self, d_model, d_k=32):
        super().__init__()
        self.d_k = d_k
        self.q_proj = nn.Linear(d_model, d_k)
        self.k_proj = nn.Linear(d_model, d_k)
        self.v_proj = nn.Linear(d_model, d_k)
        self.out_proj = nn.Linear(d_k, d_model)

    def forward(self, z_b, z_others):
        """
        z_b: [batch, patches, dim]
        z_others: [batch, other_bands, patches, dim]
        """
        batch_size, patches, dim = z_b.shape
        other_bands = z_others.shape[1]

        query = self.q_proj(z_b)
        context = z_others.reshape(batch_size, other_bands * patches, dim)
        key = self.k_proj(context)
        value = self.v_proj(context)

        scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(self.d_k)
        weights = F.softmax(scores, dim=-1)
        return self.out_proj(torch.bmm(weights, value))


class LearnableSpectralDecomposition(nn.Module):
    """
    STFT decomposition with learnable mask logits.

    The masks are normalized with a softmax over bands, so every frequency bin
    satisfies sum_b M_b(f)=1. Masks are frequency-adaptive and broadcast over
    STFT frames.
    """

    def __init__(
        self,
        n_bands,
        seq_len,
        n_vars,
        win_length=None,
        hop_length=None,
        mask_temperature=1.0,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.seq_len = seq_len
        self.n_vars = n_vars
        self.win_length = win_length or max(4, seq_len // 4)
        self.hop_length = hop_length or max(1, self.win_length // 2)
        self.n_fft = self.win_length
        self.n_freq = self.n_fft // 2 + 1
        self.mask_temperature = mask_temperature

        hann = torch.hann_window(self.win_length).clamp_min(1e-4)
        self.window_raw = nn.Parameter(torch.log(torch.expm1(hann)))
        self.mask_logits = nn.Parameter(self._init_mask_logits())
        self.last_masks = None

    def _init_mask_logits(self):
        freq = torch.linspace(0.0, 1.0, self.n_freq)
        if self.n_bands == 3:
            centers = torch.tensor([0.10, 0.40, 0.80])
        else:
            centers = torch.linspace(0.10, 0.90, self.n_bands)
        bandwidth = max(0.12, 0.75 / max(self.n_bands, 1))
        logits = []
        for center in centers:
            logits.append(-((freq - center) ** 2) / (2.0 * bandwidth**2))
        return torch.stack(logits, dim=0)

    def window(self):
        return F.softplus(self.window_raw) + 1e-6

    def frequency_masks(self):
        temperature = max(float(self.mask_temperature), 1e-6)
        return F.softmax(self.mask_logits / temperature, dim=0)

    def forward(self, x, return_masks=False):
        """
        x: [batch, length, channels]
        return: list of band signals, each [batch, length, channels]
        """
        batch_size, length, channels = x.shape
        x_flat = x.permute(0, 2, 1).reshape(batch_size * channels, length)
        window = self.window().to(device=x.device, dtype=x.dtype)

        spec = torch.stft(
            x_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
            center=True,
            pad_mode="reflect",
        )

        masks = self.frequency_masks().to(device=x.device, dtype=x.dtype)
        self.last_masks = masks.detach()
        bands = []
        for band_idx in range(self.n_bands):
            mask = masks[band_idx].view(1, self.n_freq, 1)
            band_spec = spec * mask
            band_signal = torch.istft(
                band_spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=window,
                length=length,
            )
            band_signal = band_signal.reshape(batch_size, channels, length).permute(0, 2, 1)
            bands.append(band_signal)

        if return_masks:
            return bands, masks
        return bands


class VolatilityGRU(nn.Module):
    """Band-specific recurrent scale head with optional cross-band sigma input."""

    def __init__(self, input_dim, hidden_dim, output_dim, n_bands=1):
        super().__init__()
        self.cross_band_dim = (n_bands - 1) * output_dim if n_bands > 1 else 0
        self.gru = nn.GRU(
            input_size=input_dim + self.cross_band_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, z, cross_sigma=None):
        if self.cross_band_dim > 0:
            if cross_sigma is None:
                cross_sigma = z.new_zeros(z.shape[0], z.shape[1], self.cross_band_dim)
            gru_input = torch.cat([z, cross_sigma], dim=-1)
        else:
            gru_input = z

        hidden, _ = self.gru(gru_input)
        return F.softplus(self.proj(hidden)) + 1e-6


class SpecVAE(nn.Module):
    """Spectral VAE for probabilistic time-series forecasting."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_len = config.seq_len
        self.pred_len = config.pred_len
        self.patch_len = config.patch_len
        self.dynamic_dim = config.dynamic_dim
        self.hidden_layers = config.hidden_layers
        self.hidden_dim = config.hidden_dim
        self.enc_in = config.n_vars
        self.n_bands = getattr(config, "n_bands", 3)
        self.cross_attn_dk = getattr(config, "cross_attn_dk", 32)
        self.vol_hidden_dim = getattr(config, "vol_hidden_dim", 64)
        self.alpha_init = getattr(config, "alpha_init", 0.1)
        self.dropout = getattr(config, "dropout", 0.05)

        self.freq = math.ceil(self.input_len / self.patch_len)
        self.step = math.ceil(self.pred_len / self.patch_len)

        self.revin = RevIN(self.enc_in)
        self.spectral_decomp = LearnableSpectralDecomposition(
            n_bands=self.n_bands,
            seq_len=self.input_len,
            n_vars=self.enc_in,
            win_length=max(4, self.input_len // 4),
            hop_length=max(1, self.input_len // 8),
            mask_temperature=getattr(config, "mask_temperature", 1.0),
        )

        self.encoders = nn.ModuleList(
            [
                MLP(
                    f_in=self.patch_len * self.enc_in,
                    f_out=self.dynamic_dim * 2,
                    activation="relu",
                    hidden_dim=self.hidden_dim,
                    hidden_layers=self.hidden_layers,
                    dropout=self.dropout,
                )
                for _ in range(self.n_bands)
            ]
        )

        self.cross_attn = CrossBandAttention(self.dynamic_dim, self.cross_attn_dk)
        self.alpha = nn.Parameter(torch.tensor(float(self.alpha_init)))

        self.future_projs = nn.ModuleList(
            [nn.Linear(self.freq * self.dynamic_dim, self.step * self.dynamic_dim) for _ in range(self.n_bands)]
        )

        self.decoders_mu = nn.ModuleList(
            [
                MLP(
                    f_in=self.dynamic_dim,
                    f_out=self.patch_len * self.enc_in,
                    activation="relu",
                    hidden_dim=self.hidden_dim,
                    hidden_layers=self.hidden_layers,
                    dropout=self.dropout,
                )
                for _ in range(self.n_bands)
            ]
        )

        self.vol_grus = nn.ModuleList(
            [
                VolatilityGRU(
                    input_dim=self.dynamic_dim,
                    hidden_dim=self.vol_hidden_dim,
                    output_dim=self.patch_len * self.enc_in,
                    n_bands=self.n_bands,
                )
                for _ in range(self.n_bands)
            ]
        )

        self.last_future_uncertainty_map = None

    def spectral_decompose(self, x_norm, return_masks=False):
        return self.spectral_decomp(x_norm, return_masks=return_masks)

    def frequency_masks(self):
        return self.spectral_decomp.frequency_masks()

    def _patchify(self, x, num_patches):
        batch_size, length, channels = x.shape
        total_len = num_patches * self.patch_len
        if length < total_len:
            pad_len = total_len - length
            prefix = x[:, :1, :].expand(batch_size, pad_len, channels)
            x = torch.cat([prefix, x], dim=1)
        else:
            x = x[:, :total_len, :]
        return x.reshape(batch_size, num_patches, self.patch_len * channels)

    def encode(self, x):
        x_norm = self.revin(x, "norm")
        band_signals, _ = self.spectral_decompose(x_norm, return_masks=True)

        band_mu_z = []
        band_logvar_z = []
        band_z_raw = []
        for band_idx in range(self.n_bands):
            patches = self._patchify(band_signals[band_idx], self.freq)
            encoded = self.encoders[band_idx](patches)
            mu_z, logvar_z = torch.chunk(encoded, 2, dim=-1)
            logvar_z = torch.clamp(logvar_z, min=-8.0, max=8.0)
            std_z = torch.exp(0.5 * logvar_z)
            eps = torch.randn_like(std_z)
            z = mu_z + eps * std_z if self.training else mu_z
            band_mu_z.append(mu_z)
            band_logvar_z.append(logvar_z)
            band_z_raw.append(z)

        band_z = self._apply_cross_band_attention(band_z_raw)
        return band_mu_z, band_logvar_z, band_z, band_signals

    def _apply_cross_band_attention(self, band_z):
        if self.n_bands == 1:
            return band_z

        band_z_hat = []
        for band_idx in range(self.n_bands):
            others = [band_z[idx] for idx in range(self.n_bands) if idx != band_idx]
            others = torch.stack(others, dim=1)
            cross_out = self.cross_attn(band_z[band_idx], others)
            band_z_hat.append(band_z[band_idx] + self.alpha * cross_out)
        return band_z_hat

    def decode_band_location(self, z_past, band_idx):
        batch_size = z_past.shape[0]

        x_mu = self.decoders_mu[band_idx](z_past)
        x_mu = x_mu.reshape(batch_size, self.freq, self.patch_len, self.enc_in)
        x_mu = x_mu.reshape(batch_size, -1, self.enc_in)[:, : self.input_len, :]

        z_future = self.future_projs[band_idx](z_past.reshape(batch_size, -1))
        z_future = z_future.reshape(batch_size, self.step, self.dynamic_dim)

        y_mu = self.decoders_mu[band_idx](z_future)
        y_mu = y_mu.reshape(batch_size, self.step, self.patch_len, self.enc_in)
        y_mu = y_mu.reshape(batch_size, -1, self.enc_in)[:, : self.pred_len, :]

        return x_mu, y_mu, z_future

    def _decode_sigma_once(self, z_list, num_patches, seq_len, cross_sigmas=None):
        sigmas = []
        for band_idx in range(self.n_bands):
            cross_sigma = None if cross_sigmas is None else cross_sigmas[band_idx]
            sigma = self.vol_grus[band_idx](z_list[band_idx], cross_sigma=cross_sigma)
            sigma = sigma.reshape(z_list[band_idx].shape[0], num_patches, self.patch_len, self.enc_in)
            sigma = sigma.reshape(z_list[band_idx].shape[0], -1, self.enc_in)[:, :seq_len, :]
            sigmas.append(sigma)
        return sigmas

    def _cross_sigma_patches(self, sigma_list, num_patches):
        cross_sigmas = []
        for band_idx in range(self.n_bands):
            other_patches = [
                self._patchify(sigma_list[idx], num_patches)
                for idx in range(self.n_bands)
                if idx != band_idx
            ]
            if other_patches:
                cross_sigmas.append(torch.cat(other_patches, dim=-1))
            else:
                cross_sigmas.append(None)
        return cross_sigmas

    def _denorm_sigma(self, sigma):
        scale = self.revin.stdev
        if self.revin.affine:
            affine = self.revin.affine_weight.abs().view(1, 1, -1).clamp_min(1e-6)
            sigma = sigma / affine
        return sigma * scale

    def _build_uncertainty_map(self, band_sigmas):
        masks = self.frequency_masks().to(device=band_sigmas[0].device, dtype=band_sigmas[0].dtype)
        sigma_stack = torch.stack(band_sigmas, dim=0)
        var_map = torch.einsum("kf,kbtc->bftc", masks, sigma_stack.pow(2))
        return torch.sqrt(var_map.clamp_min(1e-12))

    def decode(self, band_z):
        band_x_mu = []
        band_y_mu = []
        band_z_future = []
        for band_idx in range(self.n_bands):
            x_mu, y_mu, z_future = self.decode_band_location(band_z[band_idx], band_idx)
            band_x_mu.append(x_mu)
            band_y_mu.append(y_mu)
            band_z_future.append(z_future)

        init_x_sigma = self._decode_sigma_once(band_z, self.freq, self.input_len)
        init_y_sigma = self._decode_sigma_once(band_z_future, self.step, self.pred_len)
        band_x_sigma = self._decode_sigma_once(
            band_z,
            self.freq,
            self.input_len,
            cross_sigmas=self._cross_sigma_patches(init_x_sigma, self.freq),
        )
        band_y_sigma = self._decode_sigma_once(
            band_z_future,
            self.step,
            self.pred_len,
            cross_sigmas=self._cross_sigma_patches(init_y_sigma, self.step),
        )

        x_mu_norm = sum(band_x_mu)
        y_mu_norm = sum(band_y_mu)
        x_mu = self.revin(x_mu_norm, "denorm")
        y_mu = self.revin(y_mu_norm, "denorm")

        x_sigma_norm = torch.sqrt(sum(sigma.pow(2) for sigma in band_x_sigma).clamp_min(1e-12))
        y_sigma_norm = torch.sqrt(sum(sigma.pow(2) for sigma in band_y_sigma).clamp_min(1e-12))
        x_sigma = self._denorm_sigma(x_sigma_norm)
        y_sigma = self._denorm_sigma(y_sigma_norm)

        band_y_sigma_orig = [self._denorm_sigma(sigma) for sigma in band_y_sigma]
        self.last_future_uncertainty_map = self._build_uncertainty_map(band_y_sigma_orig)

        return (
            x_mu,
            y_mu,
            x_sigma,
            y_sigma,
            band_x_mu,
            band_y_mu,
            band_x_sigma,
            band_y_sigma,
        )

    def forward(self, x):
        band_mu_z, band_logvar_z, band_z, band_signals = self.encode(x)
        (
            x_mu,
            y_mu,
            x_sigma,
            y_sigma,
            band_x_mu,
            band_y_mu,
            band_x_sigma,
            band_y_sigma,
        ) = self.decode(band_z)

        return (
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
        )

    @torch.no_grad()
    def sample(self, x, num_samples=100):
        was_training = self.training
        self.eval()
        band_mu_z, band_logvar_z, _, _ = self.encode(x)
        band_std_z = [torch.exp(0.5 * logvar) for logvar in band_logvar_z]

        samples = []
        for _ in range(num_samples):
            sampled_z = []
            for band_idx in range(self.n_bands):
                eps = torch.randn_like(band_std_z[band_idx])
                sampled_z.append(band_mu_z[band_idx] + eps * band_std_z[band_idx])
            sampled_z = self._apply_cross_band_attention(sampled_z)
            _, y_mu, _, y_sigma, _, _, _, _ = self.decode(sampled_z)
            samples.append(y_mu + torch.randn_like(y_mu) * y_sigma)

        if was_training:
            self.train()
        return torch.stack(samples, dim=1)

    def kl_divergence(self, band_mu_z, band_logvar_z):
        kl_total = band_mu_z[0].new_tensor(0.0)
        for mu, logvar in zip(band_mu_z, band_logvar_z):
            kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
            kl_total = kl_total + kl.mean()
        return kl_total

    @staticmethod
    def gaussian_nll_sigma(x, mu, sigma, reduction="mean"):
        sigma = sigma.clamp_min(1e-6)
        nll = torch.log(sigma) + 0.5 * (x - mu).pow(2) / sigma.pow(2)
        nll = nll.mean(dim=[1, 2])
        if reduction == "mean":
            return nll.mean()
        if reduction == "sum":
            return nll.sum()
        return nll

    def band_nll_loss(self, band_targets, band_mu, band_sigma, reduction="mean"):
        total = band_targets[0].new_tensor(0.0)
        for band_idx in range(self.n_bands):
            total = total + self.gaussian_nll_sigma(
                band_targets[band_idx],
                band_mu[band_idx],
                band_sigma[band_idx],
                reduction=reduction,
            )
        return total
