"""Image grids and figures."""

import numpy as np
import pytest
import torch

from vae_explorer.viz import MAX_HIGHLIGHT, grid_image, latent_figure, loss_figure


def test_grid_image_from_float_and_uint8() -> None:
    x = torch.rand(6, 1, 28, 28) * 2 - 1
    img = grid_image(x, nrow=3, scale=2, padding=2)
    assert img.mode == "RGB"
    assert img.size == (2 * (3 * 30 + 2), 2 * (2 * 30 + 2))
    u8 = np.random.default_rng(0).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    assert grid_image(u8, nrow=4, scale=1, padding=0).size == (128, 32)
    with pytest.raises(TypeError):
        grid_image(u8.astype(np.float32), nrow=4)


def test_latent_figure_caps_highlighted_classes() -> None:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(100, 2))
    labels = rng.integers(0, 10, 100)
    classes = [str(i) for i in range(10)]
    fig = latent_figure(points, labels, classes, highlight=[0, 1, 2, 3, 4], selected=5)
    # grey "other classes" trace + at most three coloured classes + the selection ring
    assert len(fig.data) == 1 + MAX_HIGHLIGHT + 1
    rows = np.concatenate([np.asarray(t.customdata) for t in fig.data[:-1]])
    assert sorted(rows.tolist()) == list(range(100))


def test_loss_figure() -> None:
    fig = loss_figure([1, 2, 3], [3.0, 2.0, 1.5], [3.2, 2.1, 1.7])
    assert [t.name for t in fig.data] == ["train", "test"]
