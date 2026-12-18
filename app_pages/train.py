"""Train it: a small VAE trained live on the server CPU, within a hard time budget.

Nothing is saved: the run lives in `st.session_state` only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st
import torch

from vae_explorer import pretrained as pt
from vae_explorer import ui
from vae_explorer.data import get_info, load_split
from vae_explorer.models import build_model
from vae_explorer.train import TrainConfig, train
from vae_explorer.viz import loss_figure

LIVE_DATASETS = ["mnist", "fashion-mnist"]
LIVE_HIDDEN = [32, 64]
LIVE_TRAIN, LIVE_TEST = 5000, 1000
LIVE_BATCH = 64
LIVE_MAX_BUDGET_S = 60
LIVE_BETAS = (0.25, 0.5, 1, 2, 4, 10, 20)
KIND_LABEL = {"vae": "VAE", "betavae": "β-VAE", "sigmavae": "σ-VAE (sets β by itself)"}
DEVICE = {"mps": "an Apple-silicon GPU", "cuda": "a GPU", "cpu": "a CPU"}
IMAGES_EVERY = 200  # steps between two refreshes of the drawings

ui.title(
    "🏋️ Train it",
    "Watch an AI learn to draw. A small model starts from random noise and trains on "
    f"{LIVE_TRAIN:,} images, live, on this server, for 30 seconds. Its copies of the test "
    "images get sharper as the error goes down.",
)


@st.cache_resource(show_spinner=False)
def live_data(dataset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_x, _ = load_split(dataset, train=True, subset=LIVE_TRAIN, seed=0)
    test_x, test_y = load_split(dataset, train=False, subset=LIVE_TEST, seed=0)
    return train_x, test_x, test_y


def live_model(
    settings: dict[str, Any], state_dict: dict[str, torch.Tensor] | None = None
) -> torch.nn.Module:
    torch.manual_seed(0)
    model = build_model(
        settings["kind"],
        get_info(settings["dataset"]).shape,
        settings["latent"],
        LIVE_HIDDEN,
        beta=settings["beta"],
    )
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return model.eval()


@torch.inference_mode()
def reconstruct(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model.decode(model.encode(x)[0])


# ---------------------------------------------------------------------------- controls

dataset = ui.dataset_choice(LIVE_DATASETS, key="live-ds", label="Train on")
with st.expander("Settings", icon="⚙️"):
    c = st.columns(4)
    kind = c[0].selectbox(
        "Model", list(KIND_LABEL), index=1, format_func=KIND_LABEL.get, key="live-kind"
    )
    beta = c[1].select_slider(
        "β",
        LIVE_BETAS,
        value=4,
        disabled=kind != "betavae",
        key="live-beta",
        help="Higher β: tidier map, blurrier copies (see the trade-off page). "
        "Only the β-VAE uses it.",
    )
    latent = c[2].select_slider("Numbers in the code", (2, 4, 8, 16), value=2, key="live-latent")
    budget = c[3].slider("Seconds", 10, LIVE_MAX_BUDGET_S, 30, 5, key="live-budget")
settings = {
    "dataset": dataset,
    "kind": kind,
    "beta": float(beta) if kind == "betavae" else 1.0,
    "latent": int(latent),
    "budget": int(min(budget, LIVE_MAX_BUDGET_S)),
}
b1, b2 = st.columns([3, 1])
start = b1.button(
    f"Start training ({settings['budget']} s)",
    icon=":material/play_arrow:",
    type="primary",
    width="stretch",
    key="live-go",
)
# Any click reruns the script, which interrupts a running training loop; partial results stay.
b2.button("Stop", icon=":material/stop:", width="stretch", key="live-stop")


# ---------------------------------------------------------------------------- display


def slots() -> dict[str, Any]:
    status = st.empty()
    progress = st.empty()
    recon = st.empty()
    chart, samples = st.columns([1.4, 1], gap="medium")
    return {
        "status": status,
        "progress": progress,
        "recon": recon,
        "chart": chart.empty(),
        "samples": samples.empty(),
        "compare": st.container(),
    }


def render_chart(state: dict[str, Any], s: dict[str, Any]) -> None:
    if not state["step_losses"]:
        return
    steps, losses = zip(*state["step_losses"], strict=True)
    window = 20
    smooth = (
        np.convolve(losses, np.ones(window) / window, mode="valid")
        if len(losses) > window
        else losses
    )
    history = state["history"]
    fig = loss_figure(
        steps[len(steps) - len(smooth) :],
        smooth,
        history.get("test_loss"),
        x_title="training step",
        test_x=history.get("step"),
        height=280,
        dark=ui.is_dark(),
        y_title="error (lower is better)",
    )
    s["chart"].plotly_chart(
        fig,
        theme=None,
        key=f"live-chart-{state['steps']}-{len(history.get('step', []))}",
        config={"displayModeBar": False},
    )


def render_images(model: torch.nn.Module, s: dict[str, Any], step: int) -> None:
    _, test_x, _ = live_data(st.session_state["live"]["settings"]["dataset"])
    originals = test_x[:8]
    with s["recon"].container():
        st.markdown("##### Copies of 8 test images")
        st.image(
            ui.grid(torch.cat([originals, reconstruct(model, originals)]), nrow=8, scale=3),
            caption=f"Top: test images. Bottom: the model's copies after {step} steps.",
            width="stretch",
        )


def render_live(state: dict[str, Any], s: dict[str, Any], final: bool) -> None:
    settings = state["settings"]
    history = state["history"]
    message = {"done": "Done", "stopped": "Stopped", "failed": "Failed"}.get(
        state["status"], "Running"
    )
    test_part = ""
    if history.get("test_mse"):
        test_part = f" Error on {LIVE_TEST:,} new images: MSE {history['test_mse'][-1]:.4f}."
    s["status"].info(
        f"{message}: {state['steps']} training steps in {state['elapsed']:.0f} s.{test_part}"
    )
    s["progress"].empty()
    render_chart(state, s)
    if state["state_dict"] is None:
        return
    model = live_model(settings, state["state_dict"])
    render_images(model, s, state["steps"])
    z = torch.randn(16, settings["latent"], generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        samples = model.decode(z)
    with s["samples"].container():
        st.markdown("##### New images")
        st.image(ui.grid(samples, nrow=4, scale=2), width="stretch")
    if final:
        compare_with_pretrained(settings, model, s)


def compare_with_pretrained(
    settings: dict[str, Any], model: torch.nn.Module, s: dict[str, Any]
) -> None:
    try:
        manifest = pt.cached_manifest()
    except (pt.PretrainedUnavailable, pt.ManifestError):
        return
    name = ui.find(
        manifest, settings["dataset"], settings["kind"], settings["latent"], settings["beta"]
    )
    with s["compare"]:
        if name is None:
            return
        try:
            pretrained_model = pt.cached_model(name)
        except pt.PretrainedUnavailable:
            return
        _, test_x, _ = live_data(settings["dataset"])
        originals = test_x[:8]
        m = manifest["models"][name]["metrics"]
        st.markdown("##### Your model vs. the same model trained for longer")
        st.image(
            ui.grid(
                torch.cat(
                    [
                        originals,
                        reconstruct(model, originals),
                        reconstruct(pretrained_model, originals),
                    ]
                ),
                nrow=8,
                scale=3,
            ),
            width="stretch",
        )
        st.caption(
            f"Rows: test images, your model ({st.session_state['live']['elapsed']:.0f} s on "
            f"{LIVE_TRAIN:,} images), and the pretrained one ({m['epochs_run']} passes over the "
            f"full training set, {m['train_time_s'] / 60:.0f} min on "
            f"{DEVICE.get(m['device'], m['device'])}; test MSE {m['test_mse']:.4f})."
        )


def run_live(settings: dict[str, Any], s: dict[str, Any]) -> None:
    try:
        with st.spinner("Loading the images (downloaded on first use)…"):
            train_x, test_x, _ = live_data(settings["dataset"])
    except RuntimeError as exc:
        st.error(str(exc))
        return
    model = live_model(settings).train()
    state: dict[str, Any] = {
        "settings": settings,
        "status": "running",
        "step_losses": [],
        "history": {},
        "state_dict": None,
        "steps": 0,
        "elapsed": 0.0,
    }
    st.session_state["live"] = state
    last_image_step = [0]

    def callback(p) -> bool:
        state.update(
            step_losses=list(p.step_losses),
            history={k: list(v) for k, v in p.history.items()},
            steps=p.step,
            elapsed=p.elapsed_s,
            state_dict={k: v.detach().clone() for k, v in p.model.state_dict().items()},
        )
        s["progress"].progress(
            min(p.elapsed_s / settings["budget"], 1.0),
            text=f"Training… {p.elapsed_s:.0f} / {settings['budget']} s · step {p.step}",
        )
        render_chart(state, s)
        if p.step - last_image_step[0] >= IMAGES_EVERY or last_image_step[0] == 0:
            last_image_step[0] = max(p.step, 1)
            was_training = p.model.training
            p.model.eval()
            render_images(p.model, s, p.step)
            p.model.train(was_training)
        return True

    config = TrainConfig(
        epochs=10_000,
        batch_size=LIVE_BATCH,
        lr=1e-3,
        patience=None,
        time_budget_s=settings["budget"],
        callback_every=25,
        seed=0,
    )
    try:
        result = train(
            model, train_x, test_x, config, device=torch.device("cpu"), callback=callback
        )
    except FloatingPointError as exc:
        state["status"] = "failed"
        s["status"].error(f"Training diverged: {exc}")
        return
    state.update(
        status="done",
        history=result.history,
        step_losses=result.step_losses,
        steps=result.steps,
        elapsed=result.train_time_s,
        state_dict={k: v.detach().clone() for k, v in result.model.state_dict().items()},
    )
    render_live(state, s, final=True)


s = slots()
if start:
    run_live(settings, s)
elif "live" in st.session_state:
    state = st.session_state["live"]
    if state["status"] == "running":
        state["status"] = "stopped"
    render_live(state, s, final=True)
else:
    s["status"].info("Press Start. The first run downloads the images (a few seconds).")

with ui.curious():
    st.markdown(
        f"- Model: the same convolutional VAE as the pretrained ones, with channels "
        f"{LIVE_HIDDEN}, trained with Adam (learning rate 10⁻³, batches of {LIVE_BATCH}) on "
        f"{LIVE_TRAIN:,} training images. The test curve uses {LIVE_TEST:,} test images.\n"
        "- The error shown is the model's own loss per image: squared error + β·KL for the "
        "VAE and β-VAE, negative ELBO (in nats) for the σ-VAE, so curves of different models "
        "are not on the same scale.\n"
        f"- The run stops at the time budget (at most {LIVE_MAX_BUDGET_S} s). It runs on the "
        "server CPU and nothing is saved.\n"
        "- To train the full grid yourself, clone the repository: see the README."
    )

ui.next_link("how", "How it works", "📖")
