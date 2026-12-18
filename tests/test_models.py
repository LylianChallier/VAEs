"""Model shapes, finite losses, and fixed-seed equality with the original bvae.py / svae.py."""

import json
import math
from pathlib import Path

import pytest
import torch

from vae_explorer.models import BetaVAE, SigmaVAE, build_model

REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "reference_outputs.json").read_text())
CLASSES = {"beta": BetaVAE, "sigma": SigmaVAE}


def _picks(t: torch.Tensor, n: int = 64) -> torch.Tensor:
    flat = t.detach().flatten()
    return flat[torch.linspace(0, flat.numel() - 1, n).long()]


@pytest.mark.parametrize("name", sorted(REFERENCE["cases"]))
def test_outputs_match_original_code(name: str) -> None:
    case = REFERENCE["cases"][name]
    cls = CLASSES[name.split("_")[0]]
    kwargs = case["kwargs"]
    torch.manual_seed(0)
    model = cls(**kwargs)
    torch.manual_seed(1)
    shape = (kwargs["input_channels"], kwargs["input_height"], kwargs["input_width"])
    x = torch.rand(2, *shape) * 2 - 1
    model.train()
    torch.manual_seed(2)
    recon, mu, log_var = model(x)
    losses = model.loss_function(recon, x, mu, log_var)
    model.eval()
    torch.manual_seed(3)
    with torch.no_grad():
        samples = model.sample(2)

    close = dict(rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(_picks(recon), torch.tensor(case["recon_picks"]), **close)
    torch.testing.assert_close(mu.flatten(), torch.tensor(case["mu"]), **close)
    torch.testing.assert_close(log_var.flatten(), torch.tensor(case["log_var"]), **close)
    torch.testing.assert_close(_picks(samples), torch.tensor(case["samples_picks"]), **close)
    assert math.isclose(recon.sum().item(), case["recon_sum"], rel_tol=1e-4, abs_tol=1e-3)
    for key, value in case["losses"].items():
        assert math.isclose(losses[key].item(), value, rel_tol=1e-5), key


@pytest.mark.parametrize("kind", ["vae", "betavae", "sigmavae"])
@pytest.mark.parametrize(
    ("shape", "hidden_dims"), [((1, 28, 28), [32, 64]), ((3, 32, 32), [32, 64, 128])]
)
def test_shapes_and_finite_losses(
    kind: str, shape: tuple[int, int, int], hidden_dims: list[int]
) -> None:
    torch.manual_seed(0)
    model = build_model(kind, shape, latent_dim=8, hidden_dims=hidden_dims, beta=4.0)
    x = torch.rand(4, *shape) * 2 - 1
    recon, mu, log_var = model(x)
    assert recon.shape == x.shape
    assert mu.shape == log_var.shape == (4, 8)
    assert recon.min() >= -1 and recon.max() <= 1
    losses = model.loss_function(recon, x, mu, log_var)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["loss"].backward()
    assert model.sample(3).shape == (3, *shape)


@pytest.mark.parametrize(
    ("shape", "hidden_dims"), [((1, 28, 28), [32, 64]), ((3, 32, 32), [32, 64, 128])]
)
def test_bce_is_bernoulli_nll_on_pixels_in_minus_one_one(
    shape: tuple[int, int, int], hidden_dims: list[int]
) -> None:
    torch.manual_seed(0)
    model = build_model(
        "betavae", shape, latent_dim=8, hidden_dims=hidden_dims, beta=4.0, recon_loss_type="bce"
    )
    x = torch.rand(4, *shape) * 2 - 1
    recon, mu, log_var = model(x)
    losses = model.loss_function(recon, x, mu, log_var)
    assert all(torch.isfinite(v) for v in losses.values())

    p, y = (recon + 1) / 2, (x + 1) / 2
    nll = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).sum() / 4
    torch.testing.assert_close(losses["recon_loss"], nll)
    losses["loss"].backward()

    binary = torch.where(torch.rand(4, *shape) > 0.5, 1.0, -1.0)
    perfect = model.loss_function(binary, binary, mu.detach(), log_var.detach())
    assert perfect["recon_loss"].item() == 0.0


def test_vae_kind_forces_beta_one() -> None:
    model = build_model("vae", (1, 28, 28), latent_dim=2, hidden_dims=[32, 64], beta=10.0)
    assert model.beta == 1.0


def test_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        build_model("gan", (1, 28, 28), latent_dim=2, hidden_dims=[32])
