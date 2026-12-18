"""Training loop shared by the offline pretraining script and the live mode of the app.

The loop works on in-memory tensors, evaluates on the test set at the end of each epoch, keeps
the weights with the best test loss, and stops on the first of: epoch cap, early stopping, time
budget, or a callback asking to stop (the app's "Stop" button).
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from vae_explorer.data import iterate_batches


def pick_device(preferred: str = "auto") -> torch.device:
    """`auto` picks mps > cuda > cpu."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    patience: int | None = 5
    """Stop after this many epochs without improvement of the test loss (None: never)."""
    min_delta: float = 0.0
    time_budget_s: float | None = None
    callback_every: int = 100
    """Call the callback every this many steps (and after each evaluation)."""
    seed: int = 0


@dataclass
class Progress:
    """What the callback sees."""

    step: int
    epoch: int
    elapsed_s: float
    step_losses: list[tuple[int, float]]
    history: dict[str, list[float]]
    model: nn.Module


@dataclass
class TrainResult:
    model: nn.Module
    history: dict[str, list[float]]
    step_losses: list[tuple[int, float]]
    epochs_run: int
    best_epoch: int
    steps: int
    train_time_s: float
    stop_reason: str
    device: str
    best_metrics: dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def evaluate(
    model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int = 500
) -> dict[str, float]:
    """Per-image averages of the model's loss terms, plus the per-pixel MSE in [0, 1] units.

    `loss` is the model's own objective (negative ELBO for the σ-VAE, reconstruction error
    + β·KL for the β-VAE family). `mse` is comparable across all models.
    """
    was_training = model.training
    model.eval()
    totals = {"loss": 0.0, "recon_loss": 0.0, "kl_loss": 0.0, "mse": 0.0}
    for idx in iterate_batches(len(x), batch_size, shuffle=False):
        xb = x[idx].to(device)
        recon, mu, log_var = model(xb)
        terms = model.loss_function(recon, xb, mu, log_var)
        n = len(idx)
        for key in ("loss", "recon_loss", "kl_loss"):
            totals[key] += terms[key].item() * n
        totals["mse"] += ((recon - xb) / 2).pow(2).mean(dim=(1, 2, 3)).sum().item()
    model.train(was_training)
    return {k: v / len(x) for k, v in totals.items()}


def train(
    model: nn.Module,
    train_x: torch.Tensor,
    test_x: torch.Tensor,
    config: TrainConfig,
    device: torch.device | None = None,
    callback: Callable[[Progress], bool | None] | None = None,
) -> TrainResult:
    """Train `model` with Adam and return the best weights (by test loss) and the history.

    `callback(progress)` may return False to stop training early.
    """
    if len(train_x) < 2 or len(test_x) == 0:
        raise ValueError("Need at least 2 training images and 1 test image")
    device = device or pick_device()
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    batch_size = min(config.batch_size, len(train_x))

    history: dict[str, list[float]] = {
        "epoch": [],
        "step": [],
        "time_s": [],
        "train_loss": [],
        "test_loss": [],
        "test_recon_loss": [],
        "test_kl_loss": [],
        "test_mse": [],
    }
    step_losses: list[tuple[int, float]] = []
    best_loss, best_epoch, best_state, best_metrics = float("inf"), 0, None, {}
    epochs_without_improvement = 0
    step, epoch, stop_reason = 0, 0, "epochs"
    start = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - start

    def out_of_time() -> bool:
        return config.time_budget_s is not None and elapsed() >= config.time_budget_s

    def notify() -> bool:
        if callback is None:
            return True
        progress = Progress(step, epoch, elapsed(), step_losses, history, model)
        return callback(progress) is not False

    stop = False
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss, epoch_steps = 0.0, 0
        for idx in iterate_batches(
            len(train_x), batch_size, shuffle=True, generator=generator, drop_last=True
        ):
            xb = train_x[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, mu, log_var = model(xb)
            loss = model.loss_function(recon, xb, mu, log_var)["loss"]
            loss.backward()
            optimizer.step()
            step += 1
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite loss at step {step} (epoch {epoch})")
            epoch_loss += loss_value
            epoch_steps += 1
            step_losses.append((step, loss_value))
            if out_of_time():
                stop, stop_reason = True, "time_budget"
                break
            if config.callback_every and step % config.callback_every == 0 and not notify():
                stop, stop_reason = True, "callback"
                break

        metrics = evaluate(model, test_x, device)
        history["epoch"].append(epoch)
        history["step"].append(step)
        history["time_s"].append(round(elapsed(), 3))
        history["train_loss"].append(epoch_loss / max(epoch_steps, 1))
        history["test_loss"].append(metrics["loss"])
        history["test_recon_loss"].append(metrics["recon_loss"])
        history["test_kl_loss"].append(metrics["kl_loss"])
        history["test_mse"].append(metrics["mse"])

        if metrics["loss"] < best_loss - config.min_delta:
            best_loss, best_epoch, best_metrics = metrics["loss"], epoch, metrics
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if stop:
            break
        if not notify():
            stop_reason = "callback"
            break
        if config.patience is not None and epochs_without_improvement >= config.patience:
            stop_reason = "early_stopping"
            break
        if out_of_time():
            stop_reason = "time_budget"
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainResult(
        model=model,
        history=history,
        step_losses=step_losses,
        epochs_run=epoch,
        best_epoch=best_epoch,
        steps=step,
        train_time_s=round(elapsed(), 3),
        stop_reason=stop_reason,
        device=str(device),
        best_metrics=best_metrics,
    )
