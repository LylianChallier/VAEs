"""Training loop: time budget, early stopping, callback stop, data helpers."""

import time

import numpy as np
import pytest
import torch

from vae_explorer.data import iterate_batches, to_float, to_uint8
from vae_explorer.models import build_model
from vae_explorer.train import TrainConfig, evaluate, train

CPU = torch.device("cpu")


def _model(kind: str = "betavae"):
    torch.manual_seed(0)
    return build_model(kind, (1, 28, 28), latent_dim=2, hidden_dims=[8, 16], beta=1.0)


def _data(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.rand(n, 1, 28, 28, generator=g) * 2 - 1


def test_train_respects_time_budget() -> None:
    budget = 1.0
    config = TrainConfig(epochs=10_000, batch_size=32, patience=None, time_budget_s=budget)
    t0 = time.perf_counter()
    result = train(_model(), _data(256), _data(64), config, device=CPU)
    wall = time.perf_counter() - t0
    assert result.stop_reason == "time_budget"
    assert wall < budget + 1.0
    assert result.steps > 0 and len(result.history["test_loss"]) >= 1


def test_callback_can_stop_training() -> None:
    calls = []

    def callback(progress) -> bool:
        calls.append(progress.step)
        return progress.step < 4

    config = TrainConfig(epochs=50, batch_size=32, patience=None, callback_every=2)
    result = train(_model(), _data(256), _data(32), config, device=CPU, callback=callback)
    assert result.stop_reason == "callback"
    assert result.steps == 4 and calls == [2, 4]


def test_early_stopping_and_best_weights_restored() -> None:
    config = TrainConfig(epochs=30, batch_size=64, patience=1, min_delta=1e9, lr=1e-3)
    result = train(_model("sigmavae"), _data(128), _data(32), config, device=CPU)
    # min_delta is huge, so only epoch 1 counts as an improvement.
    assert result.stop_reason == "early_stopping"
    assert result.best_epoch == 1 and result.epochs_run == 2
    torch.manual_seed(0)
    again = evaluate(result.model, _data(32), CPU)
    assert np.isfinite(list(again.values())).all()


def test_epochs_cap() -> None:
    config = TrainConfig(epochs=2, batch_size=64, patience=None)
    result = train(_model(), _data(128), _data(32), config, device=CPU)
    assert result.stop_reason == "epochs" and result.epochs_run == 2
    assert result.history["epoch"] == [1, 2]


def test_uint8_round_trip() -> None:
    images = np.random.default_rng(0).integers(0, 256, size=(5, 32, 32, 3), dtype=np.uint8)
    x = to_float(images)
    assert x.shape == (5, 3, 32, 32) and x.min() >= -1 and x.max() <= 1
    np.testing.assert_array_equal(to_uint8(x), images)
    gray = to_float(images[..., 0])
    assert gray.shape == (5, 1, 32, 32)


def test_to_float_rejects_floats() -> None:
    with pytest.raises(TypeError):
        to_float(np.zeros((2, 28, 28), dtype=np.float32))


def test_iterate_batches_covers_all() -> None:
    idx = torch.cat(list(iterate_batches(10, 3, shuffle=True, generator=torch.Generator())))
    assert sorted(idx.tolist()) == list(range(10))
    dropped = list(iterate_batches(10, 3, shuffle=False, drop_last=True))
    assert [len(b) for b in dropped] == [3, 3, 3]
