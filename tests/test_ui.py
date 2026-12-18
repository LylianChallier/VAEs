import numpy as np
import torch

from vae_explorer import ui
from vae_explorer.models import build_model


def test_class_rows_orders_by_error() -> None:
    labels = np.array([3, 1, 3, 3, 1])
    error = np.array([0.5, 0.1, 0.2, 0.9, 0.05])
    assert ui.class_rows(labels, 3) == [0, 2, 3]
    assert ui.class_rows(labels, 3, error) == [2, 0, 3]
    assert ui.class_rows(labels, 1, error) == [4, 1]
    assert ui.class_rows(labels, 7, error) == []


def test_find_matches_every_setting() -> None:
    manifest = {
        "models": {
            "mnist-vae-z2": {"dataset": "mnist", "kind": "vae", "latent_dim": 2, "beta": 1.0},
            "mnist-betavae-b4-z2": {
                "dataset": "mnist",
                "kind": "betavae",
                "latent_dim": 2,
                "beta": 4.0,
            },
        }
    }
    assert ui.find(manifest, "mnist", "vae", 2) == "mnist-vae-z2"
    assert ui.find(manifest, "mnist", "betavae", 2, 4.0) == "mnist-betavae-b4-z2"
    assert ui.find(manifest, "mnist", "betavae", 16, 4.0) is None


def test_reconstruction_error_shape_and_sign() -> None:
    torch.manual_seed(0)
    model = build_model("vae", (1, 28, 28), 2, [8, 16]).eval()
    images = np.random.default_rng(0).integers(0, 256, (5, 28, 28, 1), dtype=np.uint8)
    error = ui.reconstruction_error(model, images)
    assert error.shape == (5,)
    assert np.all(error >= 0)
