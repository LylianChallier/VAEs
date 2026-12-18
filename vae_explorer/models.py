"""Convolutional VAE, β-VAE and σ-VAE.

`BetaVAE` is the Gaussian VAE of Kingma & Welling (2014) with the β weight on the KL term
of Higgins et al. (2017); β = 1 gives the standard VAE. `SigmaVAE` replaces the reconstruction
error by a Gaussian (or Laplace) negative log-likelihood whose scale is computed analytically
from the batch, as in Rybkin et al. (2021).

Both share the same encoder/decoder. Moved from `bvae.py` and `svae.py` without changing the maths:
`tests/test_models.py` checks fixed-seed outputs against the original code.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvVAE(nn.Module):
    """Encoder/decoder shared by `BetaVAE` and `SigmaVAE`.

    Encoder: stride-2 conv blocks (Conv → BatchNorm → LeakyReLU), then two linear heads for μ
    and log σ². Decoder: linear projection, stride-2 transposed conv blocks, a last upsampling
    block and a 3×3 conv with a Tanh output, so images are expected in [-1, 1].

    The decoder upsamples by 2 per block, so the output size matches the input only for some
    depths: 28×28 works with up to 2 blocks, 32×32 with up to 5.
    """

    def __init__(
        self,
        input_channels: int,
        input_height: int,
        input_width: int,
        latent_dim: int,
        hidden_dims: list[int],
        recon_loss_type: str,
        beta: float,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.latent_dim = latent_dim
        self.recon_loss_type = recon_loss_type.lower()
        self.beta = beta
        self.hidden_dims = list(hidden_dims)

        # Encoder
        modules = []
        in_channels = input_channels
        for h_dim in self.hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(),
                )
            )
            in_channels = h_dim
        self.encoder_conv = nn.Sequential(*modules)

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_height, input_width)
            self.conv_shape = self.encoder_conv(dummy).shape
        self.flat_size = math.prod(self.conv_shape[1:])

        self.fc_mu = nn.Linear(self.flat_size, latent_dim)
        self.fc_var = nn.Linear(self.flat_size, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flat_size)
        reversed_dims = self.hidden_dims[::-1]
        modules = []
        for i in range(len(reversed_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        reversed_dims[i],
                        reversed_dims[i + 1],
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                    ),
                    nn.BatchNorm2d(reversed_dims[i + 1]),
                    nn.LeakyReLU(),
                )
            )
        self.decoder_conv = nn.Sequential(*modules)
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(
                reversed_dims[-1],
                reversed_dims[-1],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            nn.BatchNorm2d(reversed_dims[-1]),
            nn.LeakyReLU(),
            nn.Conv2d(reversed_dims[-1], out_channels=input_channels, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean and log-variance of q(z | x)."""
        # flatten (not view): MPS can return non-contiguous conv outputs. Same values.
        h = self.encoder_conv(x).flatten(1)
        return self.fc_mu(h), self.fc_var(h)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample z = μ + σ·ε with ε ~ N(0, I)."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent vectors of shape [B, latent_dim] to images in [-1, 1]."""
        h = self.decoder_input(z)
        h = h.view(z.size(0), self.conv_shape[1], self.conv_shape[2], self.conv_shape[3])
        return self.final_layer(self.decoder_conv(h))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (reconstruction, μ, log σ²)."""
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var

    @staticmethod
    def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """KL(q(z | x) || N(0, I)), summed over the batch and latent dimensions."""
        return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())

    def sample(self, num_samples: int, device: torch.device | None = None) -> torch.Tensor:
        """Decode `num_samples` draws from the prior N(0, I)."""
        if device is None:
            device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)


class BetaVAE(_ConvVAE):
    """β-VAE: reconstruction error + β · KL. With β = 1 this is the standard VAE.

    Parameters
    ----------
    input_channels, input_height, input_width
        Image shape (1×28×28 for MNIST, 3×32×32 for CIFAR-10).
    latent_dim
        Dimension of the latent space.
    hidden_dims
        Channels of the encoder conv blocks (reversed for the decoder). Default [32, 64].
    recon_loss_type
        'mse', 'l1' or 'bce' (Bernoulli on pixels mapped to [0, 1]), summed over pixels.
    beta
        Weight of the KL term.
    """

    def __init__(
        self,
        input_channels: int,
        input_height: int,
        input_width: int,
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        recon_loss_type: str = "mse",
        beta: float = 1.0,
    ) -> None:
        super().__init__(
            input_channels,
            input_height,
            input_width,
            latent_dim,
            hidden_dims if hidden_dims is not None else [32, 64],
            recon_loss_type,
            beta,
        )

    def loss_function(
        self, recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return the per-image averages of the total loss, reconstruction error and KL."""
        batch_size = x.size(0)
        if self.recon_loss_type == "mse":
            recon_loss = F.mse_loss(recon_x, x, reduction="sum")
        elif self.recon_loss_type == "l1":
            recon_loss = F.l1_loss(recon_x, x, reduction="sum")
        elif self.recon_loss_type == "bce":
            # Pixels and the tanh output live in [-1, 1]; the Bernoulli likelihood needs [0, 1].
            # (tanh(a) + 1) / 2 = sigmoid(2a): a Bernoulli decoder with logits 2a.
            recon_loss = F.binary_cross_entropy((recon_x + 1) / 2, (x + 1) / 2, reduction="sum")
        else:
            raise ValueError(
                f"Unknown reconstruction loss type: {self.recon_loss_type}, "
                "please use 'mse', 'l1' or 'bce'"
            )
        kl_loss = self.kl_divergence(mu, log_var)
        total_loss = (recon_loss + self.beta * kl_loss) / batch_size
        return {
            "loss": total_loss,
            "recon_loss": recon_loss / batch_size,
            "kl_loss": kl_loss / batch_size,
        }


class SigmaVAE(_ConvVAE):
    """σ-VAE: Gaussian or Laplace negative log-likelihood with an analytic scale + β · KL.

    The scale is the batch mean of the squared (Gaussian) or absolute (Laplace) error, which is the
    maximum-likelihood σ² (or b) for a shared scale.

    Parameters
    ----------
    input_channels, input_height, input_width
        Image shape.
    latent_dim
        Dimension of the latent space.
    hidden_dims
        Channels of the encoder conv blocks. Default [32, 64, 128, 256] (32×32 inputs only).
    recon_loss_type
        'gaussian' or 'laplace'.
    beta
        Weight of the KL term.
    """

    def __init__(
        self,
        input_channels: int = 1,
        input_height: int = 28,
        input_width: int = 28,
        latent_dim: int = 10,
        hidden_dims: list[int] | None = None,
        recon_loss_type: str = "gaussian",
        beta: float = 1,
    ) -> None:
        super().__init__(
            input_channels,
            input_height,
            input_width,
            latent_dim,
            hidden_dims if hidden_dims is not None else [32, 64, 128, 256],
            recon_loss_type,
            beta,
        )

    def loss_function(
        self, recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return the per-image averages of the negative ELBO, the NLL and the KL."""
        batch_size = x.size(0)
        if self.recon_loss_type == "gaussian":
            scale = torch.mean((x - recon_x) ** 2)
            recon_loss = -0.5 * torch.sum(
                ((x - recon_x) ** 2) / scale + torch.log(scale) + math.log(2 * math.pi)
            )
        elif self.recon_loss_type == "laplace":
            scale = torch.mean(torch.abs(x - recon_x))
            recon_loss = -torch.sum(torch.abs(x - recon_x) / scale + torch.log(2 * scale))
        else:
            raise ValueError(
                f"Unknown reconstruction loss type: {self.recon_loss_type}, "
                "please use 'gaussian' or 'laplace'"
            )
        kl_loss = self.kl_divergence(mu, log_var)
        total_loss = (-recon_loss + self.beta * kl_loss) / batch_size
        return {
            "loss": total_loss,
            "recon_loss": -recon_loss / batch_size,
            "kl_loss": kl_loss / batch_size,
        }


MODEL_KINDS = ("vae", "betavae", "sigmavae")


def build_model(
    kind: str,
    image_shape: tuple[int, int, int],
    latent_dim: int,
    hidden_dims: list[int],
    beta: float = 1.0,
    recon_loss_type: str | None = None,
) -> BetaVAE | SigmaVAE:
    """Build a model from its kind ('vae', 'betavae' or 'sigmavae') and settings.

    'vae' is a `BetaVAE` with β forced to 1. The default reconstruction loss is 'mse' for the β-VAE
    family and 'gaussian' for the σ-VAE.
    """
    channels, height, width = image_shape
    if kind in ("vae", "betavae"):
        return BetaVAE(
            channels,
            height,
            width,
            latent_dim=latent_dim,
            hidden_dims=list(hidden_dims),
            recon_loss_type=recon_loss_type or "mse",
            beta=1.0 if kind == "vae" else beta,
        )
    if kind == "sigmavae":
        return SigmaVAE(
            channels,
            height,
            width,
            latent_dim=latent_dim,
            hidden_dims=list(hidden_dims),
            recon_loss_type=recon_loss_type or "gaussian",
            beta=beta,
        )
    raise ValueError(f"Unknown model kind {kind!r}, expected one of {MODEL_KINDS}")


def model_kwargs(model: nn.Module) -> dict[str, Any]:
    """Constructor arguments of a model, for `config.json`."""
    return {
        "input_channels": model.input_channels,
        "input_height": model.input_height,
        "input_width": model.input_width,
        "latent_dim": model.latent_dim,
        "hidden_dims": list(model.hidden_dims),
        "recon_loss_type": model.recon_loss_type,
        "beta": float(model.beta),
    }
