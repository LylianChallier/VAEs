# ---------------------------------------------------------
# Copyright (c) 2026 Lylian Challier
# Licensed under the MIT License.
# Original project: https://github.com/LylianChallier/VAEs
# ---------------------------------------------------------

"""Variational Autoencoder Explorer (Streamlit entry point).

Two tabs: pretrained models (inference only, artefacts from the Hugging Face Hub or a local folder)
and live training (a small capped run on CPU, results kept in the session only).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import streamlit as st
import torch

from vae_explorer import pretrained as pt  # first: sets the Hub download timeout
from vae_explorer.data import DATASETS, get_info, load_split, to_float
from vae_explorer.models import MODEL_KINDS, build_model
from vae_explorer.train import TrainConfig, train
from vae_explorer.viz import MAX_HIGHLIGHT, grid_image, latent_figure, loss_figure, single_image

KIND_LABEL = {"vae": "VAE", "betavae": "β-VAE", "sigmavae": "σ-VAE"}
PAPERS = {
    "Kingma & Welling 2014": "https://arxiv.org/abs/1312.6114",
    "Higgins et al. 2017": "https://openreview.net/forum?id=Sy2fzU9gl",
    "Rybkin et al. 2021": "https://arxiv.org/abs/2006.13202",
}
LIVE_DATASETS = ("mnist", "fashion-mnist")
LIVE_HIDDEN = [32, 64]
LIVE_TRAIN, LIVE_TEST = 5000, 1000
LIVE_BATCH = 64
LIVE_MAX_BUDGET_S = 60
LIVE_BETAS = (0.25, 0.5, 1, 2, 4, 10, 20)


def _available_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


torch.set_num_threads(_available_cores())
st.set_page_config(page_title="VAE Explorer", page_icon="🖼", layout="wide")


# ---------------------------------------------------------------------------- helpers


def title(dataset: str) -> str:
    return get_info(dataset).title


def fmt_beta(beta: float) -> str:
    return f"{beta:g}"


def model_label(entry: dict[str, Any]) -> str:
    label = KIND_LABEL[entry["kind"]]
    return f"{label} (β = {fmt_beta(entry['beta'])})" if entry["kind"] == "betavae" else label


@torch.inference_mode()
def decode(model: torch.nn.Module, z: torch.Tensor) -> torch.Tensor:
    return model.decode(z.float())


@torch.inference_mode()
def encode_mean(model: torch.nn.Module, images_uint8: np.ndarray) -> torch.Tensor:
    return model.encode(to_float(images_uint8))[0]


@torch.inference_mode()
def reconstruct(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Decode the posterior mean (deterministic reconstruction)."""
    return model.decode(model.encode(x)[0])


def decoder_caption(recon_loss_type: str, beta: float) -> str:
    """One line on the decoder likelihood of a model (pixels in [-1, 1])."""
    if recon_loss_type == "mse":
        return (
            f"Decoder: Gaussian with a fixed variance σ² = β/2 = {beta / 2:g} (pixels in [-1, 1])."
        )
    if recon_loss_type == "l1":
        return f"Decoder: Laplace with a fixed scale b = β = {beta:g} (pixels in [-1, 1])."
    if recon_loss_type == "gaussian":
        return (
            "Decoder: Gaussian with one variance for all pixels, set to the batch MSE at each step."
        )
    if recon_loss_type == "laplace":
        return (
            "Decoder: Laplace with one scale for all pixels, set to the batch mean absolute error."
        )
    return f"Decoder: {recon_loss_type}."


def loss_caption(kind: str) -> str:
    if kind == "sigmavae":
        return "Loss = Gaussian negative log-likelihood (nats, learned scale) + β·KL, per image."
    return "Loss = summed squared error (pixels in [-1, 1]) + β·KL, per image."


def find_model(manifest: dict[str, Any], **wanted: Any) -> str | None:
    for name, entry in manifest["models"].items():
        if all(entry[k] == v for k, v in wanted.items()):
            return name
    return None


# ---------------------------------------------------------------------------- header


def header() -> None:
    st.title("Variational Autoencoder Explorer")
    links = " · ".join(f"[{k}]({v})" for k, v in PAPERS.items())
    st.markdown(
        f"VAE, β-VAE and σ-VAE on MNIST, Fashion-MNIST and CIFAR-10. "
        f"Browse pretrained models instantly, or train a small one live. Papers: {links}."
    )
    with st.expander("How VAEs work"):
        how_vaes_work()


def how_vaes_work() -> None:
    st.markdown(
        """
A **variational autoencoder** (VAE) is a generative model. An autoencoder compresses an image
into a low-dimensional code (encoder) and rebuilds it from that code (decoder). A VAE makes the
code random: the encoder outputs a distribution q(z | x) = N(μ(x), σ²(x)), and the decoder maps any
sample z to an image. Drawing z from the prior N(0, I) and decoding it creates new images.
"""
    )
    st.image("img/vae_illustration.png", caption="Encoder, latent distribution and decoder.")
    st.markdown(
        """
**Loss.** Training maximises the evidence lower bound (ELBO), i.e. minimises a reconstruction
term plus the Kullback–Leibler divergence that pulls q(z | x) towards the prior:
"""
    )
    st.latex(
        r"\mathcal{L}(x) = \underbrace{-\mathbb{E}_{q(z|x)}[\log p(x|z)]}_{\text{reconstruction}}"
        r" + \beta \, \mathrm{KL}\big(q(z|x)\,\|\,\mathcal{N}(0, I)\big)"
    )
    st.markdown(
        """
**Reparameterisation trick.** Sampling is not differentiable, so z is written
z = μ + σ ⊙ ε with ε ~ N(0, I): the randomness moves to ε and gradients flow through μ and σ.
"""
    )
    st.image("img/reparam.png", caption="Reparameterisation trick.")
    st.markdown(
        """
**β-VAE** (Higgins et al., 2017) weights the KL term by β. β > 1 pushes the code towards the
prior: a more regular, more disentangled latent space, at the cost of blurrier reconstructions.
β < 1 favours reconstruction. β = 1 is the standard VAE.

**σ-VAE** (Rybkin et al., 2021) uses a Gaussian likelihood whose variance σ² is not fixed but
computed analytically as the mean squared error. The reconstruction term becomes a proper
log-likelihood, which balances it against the KL term without tuning β.

**Decoder likelihood.** The decoder outputs the mean x̂ = f(z) of a distribution p(x | z) over
the pixels, and the reconstruction term is its negative log-likelihood. Every model in this app
has a **Gaussian decoder**; images are scaled to [-1, 1] and the decoder ends with tanh. The
images shown are decoder means x̂, not draws from p(x | z).

- *VAE and β-VAE: fixed variance.* The summed squared error is −log p(x | z) up to a constant
  for σ² = 1/2. Dividing the loss by β shows that a β-VAE is a VAE with σ² = β/2: β and the
  decoder variance play the same role. With β = 1 the model treats errors up to σ ≈ 0.35
  (pixels in [0, 1]) as noise, one reason for the blur on CIFAR-10.
"""
    )
    st.latex(
        r"\|x - \hat x\|^2 + \beta\,\mathrm{KL}"
        r" = \beta \Big[\frac{\|x - \hat x\|^2}{2\sigma^2} + \mathrm{KL}\Big],"
        r"\qquad \sigma^2 = \beta / 2"
    )
    st.markdown(
        """
- *σ-VAE: one learned variance.* σ² is shared by all pixels and set at each step to its
  maximum-likelihood value, the batch MSE. It shrinks as reconstructions improve, like a β that
  decreases during training.
"""
    )
    st.latex(
        r"-\log p(x|z) = \tfrac{D}{2}\big(\log 2\pi\hat\sigma^2 + 1\big),"
        r"\qquad \hat\sigma^2 = \tfrac{1}{D}\|x - \hat x\|^2 \text{ (batch mean)}"
    )
    st.markdown(
        """
Other decoders, not used here:

- **Laplace** (L1 error), with a fixed or shared scale: often sharper edges than the Gaussian.
  The code has it (`recon_loss_type="l1"` for the β-VAE, `"laplace"` for the σ-VAE).
- **Bernoulli** (binary cross-entropy) for binary images; on grey levels it is not a normalised
  likelihood. The code has it (`recon_loss_type="bce"` for the β-VAE, pixels mapped to [0, 1]).
  The **continuous Bernoulli** (Loaiza-Ganem & Cunningham, 2019) fixes this for values in [0, 1].
- **Gaussian with a per-pixel variance** predicted by the decoder.
- **Discretised logistic mixture** over the 256 pixel levels (Salimans et al., 2017), used by
  NVAE and VDVAE.
- **Autoregressive decoders** such as PixelCNN (PixelVAE, Gulrajani et al., 2017): sharp images,
  but a strong decoder can ignore z (posterior collapse).
"""
    )
    st.image("img/frise.png", caption="Timeline of generative models, 2014–2020.")


# ---------------------------------------------------------------------------- pretrained tab


def pretrained_tab() -> dict[str, Any] | None:
    try:
        with st.spinner("Loading the list of pretrained models…"):
            manifest = pt.cached_manifest()
    except (pt.PretrainedUnavailable, pt.ManifestError) as exc:
        st.warning(
            f"Pretrained models are unavailable from the {pt.source_label()} ({exc}). "
            "The live training tab still works."
        )
        return None

    models = manifest["models"]
    order = list(DATASETS)
    datasets = sorted({m["dataset"] for m in models.values()}, key=order.index)
    c1, c2, c3, c4 = st.columns([1.3, 1.2, 0.8, 1])
    dataset = c1.segmented_control(
        "Dataset", datasets, default=datasets[0], required=True, format_func=title
    )
    of_ds = {n: m for n, m in models.items() if m["dataset"] == dataset}
    kinds = [k for k in MODEL_KINDS if any(m["kind"] == k for m in of_ds.values())]
    kind = c2.segmented_control(
        "Model", kinds, default=kinds[0], required=True, format_func=KIND_LABEL.get
    )
    of_kind = {n: m for n, m in of_ds.items() if m["kind"] == kind}
    latents = sorted({m["latent_dim"] for m in of_kind.values()})
    latent = c3.segmented_control("Latent dim", latents, default=latents[0], required=True)
    of_latent = {n: m for n, m in of_kind.items() if m["latent_dim"] == latent}
    betas = sorted({m["beta"] for m in of_latent.values()})
    beta = c4.segmented_control("β", betas, default=betas[0], required=True, format_func=fmt_beta)
    name = next(n for n, m in of_latent.items() if m["beta"] == beta)
    entry = models[name]

    try:
        with st.spinner("Loading the model…"):
            pt.cached_model(name)
    except pt.PretrainedUnavailable as exc:
        st.error(f"Could not load {name}: {exc}")
        return manifest

    overview(name, entry)
    st.divider()
    latent_section(name, entry)
    st.divider()
    left, right = st.columns(2)
    with left:
        interpolation_section(name, entry)
    with right:
        if entry["latent_dim"] == 2:
            manifold_section(name)
        else:
            traversal_section(name, entry)
    st.divider()
    comparison_section(manifest, entry)
    return manifest


def overview(name: str, entry: dict[str, Any]) -> None:
    m = entry["metrics"]
    st.subheader(
        f"{model_label(entry)} · {title(entry['dataset'])} · latent dim {entry['latent_dim']}"
    )
    st.caption(decoder_caption(entry["config"]["model"]["recon_loss_type"], entry["beta"]))
    cols = st.columns(5)
    cols[0].metric("Test MSE", f"{m['test_mse']:.4f}", help="Per-pixel MSE, pixels in [0, 1].")
    cols[1].metric(
        "Test KL", f"{m['test_kl_loss']:.2f}", help="KL(q(z|x) ‖ N(0, I)), nats per image."
    )
    cols[2].metric("Test loss", f"{m['test_loss']:.2f}", help=loss_caption(entry["kind"]))
    cols[3].metric(
        "Epochs", f"{m['best_epoch']} / {m['epochs_run']}", help="Best epoch / epochs run."
    )
    cols[4].metric("Train time", f"{m['train_time_s'] / 60:.1f} min", help=f"On {m['device']}.")

    rec, samp = st.columns([2.2, 1])
    with rec:
        st.image(
            str(pt.file_path(pt.cached_manifest(), name, "reconstructions")),
            caption="Test images (top) and their reconstructions from the posterior mean (bottom).",
            width="stretch",
        )
        with st.expander("Training curves"):
            losses = pt.cached_json(name, "losses")
            st.plotly_chart(
                loss_figure(losses["epoch"], losses["train_loss"], losses["test_loss"]),
                theme=None,
                key=f"curves-{name}",
            )
    with samp:
        samples_section(name, entry)


@st.fragment
def samples_section(name: str, entry: dict[str, Any]) -> None:
    key = f"samples-seed-{name}"
    if st.button("New samples", key=f"btn-{key}"):
        st.session_state[key] = int(np.random.default_rng().integers(1 << 31))
    seed = st.session_state.get(key)
    if seed is None:
        path = pt.file_path(pt.cached_manifest(), name, "samples")
        st.image(str(path), caption="64 samples from the prior N(0, I).", width="stretch")
        return
    z = torch.randn(64, entry["latent_dim"], generator=torch.Generator().manual_seed(seed))
    images = decode(pt.cached_model(name), z)
    st.image(grid_image(images, nrow=8), caption=f"64 new samples (seed {seed}).", width="stretch")


@st.fragment
def latent_section(name: str, entry: dict[str, Any]) -> None:
    info = get_info(entry["dataset"])
    lat = pt.cached_latents(name)
    two_d = entry["latent_dim"] == 2
    points = lat["mu"] if two_d else lat["pca"]
    labels = lat["labels"]
    st.subheader("Latent space")
    if two_d:
        st.caption(f"Posterior means of {len(points):,} test images. Click a point to decode it.")
        axes = ("z₁", "z₂")
    else:
        ev = lat["pca_explained"]
        st.caption(
            f"2-D PCA of the posterior means of {len(points):,} test images "
            f"({ev.sum():.0%} of the variance). Click a point to decode its full "
            f"{entry['latent_dim']}-D mean."
        )
        axes = (f"PC 1 ({ev[0]:.0%})", f"PC 2 ({ev[1]:.0%})")

    chart, side = st.columns([2.2, 1])
    with side:
        highlight = st.multiselect(
            f"Highlight up to {MAX_HIGHLIGHT} classes",
            list(range(len(info.classes))),
            default=[0, 1, 2],
            max_selections=MAX_HIGHLIGHT,
            format_func=lambda i: info.classes[i],
            key=f"highlight-{entry['dataset']}",
        )
    sel_key = f"latent-selected-{name}"
    selected = st.session_state.get(sel_key)
    with chart:
        event = st.plotly_chart(
            latent_figure(points, labels, info.classes, highlight, selected, axes),
            on_select="rerun",
            selection_mode="points",
            theme=None,
            key=f"latent-{name}",
            config={"scrollZoom": True, "displaylogo": False},
        )
    picked = event.selection.points if event and event.selection else []
    if picked and picked[0].get("customdata") is not None:
        row = picked[0]["customdata"]
        row = int(row[0] if isinstance(row, list) else row)
        if row != selected:
            st.session_state[sel_key] = row
            st.rerun(scope="fragment")

    with side:
        if selected is None:
            st.info("Click a point on the map to decode it.")
            return
        z = torch.from_numpy(lat["mu"][selected][None])
        image = decode(pt.cached_model(name), z)[0]
        st.image(
            single_image(image, scale=6),
            caption=f"Decoded mean of a test '{info.classes[labels[selected]]}'.",
        )


@st.fragment
def interpolation_section(name: str, entry: dict[str, Any]) -> None:
    st.subheader("Interpolation")
    info = get_info(entry["dataset"])
    test = pt.cached_test_images(entry["dataset"])
    images, labels = test["images"], test["labels"]
    options = list(range(len(images)))

    def label(i: int) -> str:
        return f"#{i} · {info.classes[labels[i]]}"

    a_col, b_col = st.columns(2)
    a = a_col.selectbox("Start image", options, index=0, format_func=label, key=f"interp-a-{name}")
    # Default end image: the first one of another class, so the path crosses classes.
    other = next((i for i in options if labels[i] != labels[0]), min(1, len(options) - 1))
    b = b_col.selectbox(
        "End image", options, index=other, format_func=label, key=f"interp-b-{name}"
    )
    t = st.slider("t", 0.0, 1.0, 0.5, 0.05, key=f"interp-t-{name}")
    model = pt.cached_model(name)
    mu = encode_mean(model, images[[a, b]])
    steps = torch.linspace(0, 1, 9)[:, None]
    strip = decode(model, mu[0] + steps * (mu[1] - mu[0]))
    current = decode(model, (mu[0] + t * (mu[1] - mu[0]))[None])[0]
    c1, c2, c3 = st.columns(3)
    c1.image(single_image(images[a], scale=4), caption="start")
    c2.image(single_image(current, scale=4), caption=f"decoded at t = {t:.2f}")
    c3.image(single_image(images[b], scale=4), caption="end")
    st.image(
        grid_image(strip, nrow=9),
        caption="Linear path between the two posterior means.",
        width="stretch",
    )


@st.fragment
def manifold_section(name: str) -> None:
    st.subheader("Latent grid")
    span = st.slider("Range of z₁ and z₂", 1.0, 4.0, 3.0, 0.5, key=f"manifold-{name}")
    n = 12
    axis = torch.linspace(-span, span, n)
    zy, zx = torch.meshgrid(axis.flip(0), axis, indexing="ij")
    z = torch.stack([zx.flatten(), zy.flatten()], dim=1)
    images = decode(pt.cached_model(name), z)
    st.image(
        grid_image(images, nrow=n, scale=1, padding=0),
        caption=f"Decoder output on a {n}×{n} grid over [−{span:g}, {span:g}]².",
        width=420,
    )


@st.fragment
def traversal_section(name: str, entry: dict[str, Any]) -> None:
    st.subheader("Latent traversal")
    info = get_info(entry["dataset"])
    lat = pt.cached_latents(name)
    variance = lat["mu"].var(axis=0)
    dims = [int(d) for d in np.argsort(-variance)]
    test = pt.cached_test_images(entry["dataset"])
    c1, c2 = st.columns(2)
    dim = c1.selectbox(
        "Dimension (most used first)",
        dims,
        format_func=lambda d: f"z{d + 1} · Var(μ) = {variance[d]:.2f}",
        key=f"trav-dim-{name}",
    )
    base = c2.selectbox(
        "Start from",
        list(range(len(test["images"]))),
        format_func=lambda i: f"#{i} · {info.classes[test['labels'][i]]}",
        key=f"trav-base-{name}",
    )
    span = st.slider("Range", 1.0, 5.0, 3.0, 0.5, key=f"trav-span-{name}")
    model = pt.cached_model(name)
    mu = encode_mean(model, test["images"][[base]])[0]
    values = torch.linspace(-span, span, 9)
    z = mu.repeat(9, 1)
    z[:, dim] = values
    st.image(
        grid_image(decode(model, z), nrow=9),
        caption=f"z{dim + 1} from −{span:g} to {span:g}, other dimensions fixed. "
        f"{int((variance > 0.05).sum())} of {entry['latent_dim']} dimensions have Var(μ) > 0.05.",
        width="stretch",
    )


@st.fragment
def comparison_section(manifest: dict[str, Any], entry: dict[str, Any]) -> None:
    st.subheader("Compare models")
    info = get_info(entry["dataset"])
    peers = {
        n: m
        for n, m in manifest["models"].items()
        if m["dataset"] == entry["dataset"] and m["latent_dim"] == entry["latent_dim"]
    }
    peers = dict(
        sorted(peers.items(), key=lambda kv: (MODEL_KINDS.index(kv[1]["kind"]), kv[1]["beta"]))
    )
    test = pt.cached_test_images(entry["dataset"])
    idx = st.selectbox(
        "Same test image for every model",
        list(range(len(test["images"]))),
        format_func=lambda i: f"#{i} · {info.classes[test['labels'][i]]}",
        key=f"compare-{entry['dataset']}-{entry['latent_dim']}",
    )
    x = to_float(test["images"][[idx]])
    cols = st.columns(len(peers) + 1)
    cols[0].image(single_image(test["images"][idx], scale=4), caption="input")
    rows = []
    for col, (n, m) in zip(cols[1:], peers.items(), strict=True):
        try:
            recon = reconstruct(pt.cached_model(n), x)[0]
        except pt.PretrainedUnavailable as exc:
            col.warning(f"{n}: {exc}")
            continue
        col.image(single_image(recon, scale=4), caption=model_label(m))
        rows.append(
            {
                "model": model_label(m),
                "β": m["beta"],
                "test MSE": m["metrics"]["test_mse"],
                "test KL": m["metrics"]["test_kl_loss"],
                "test loss": m["metrics"]["test_loss"],
                "epochs": m["metrics"]["epochs_run"],
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "test MSE": st.column_config.NumberColumn(format="%.4f"),
            "test KL": st.column_config.NumberColumn(format="%.2f"),
            "test loss": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        f"Latent dim {entry['latent_dim']}, {title(entry['dataset'])} test set. "
        "Test loss is each model's own objective, so compare MSE and KL across models."
    )


# ---------------------------------------------------------------------------- live tab


@st.cache_resource(show_spinner=False)
def live_data(dataset: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_x, _ = load_split(dataset, train=True, subset=LIVE_TRAIN, seed=0)
    test_x, test_y = load_split(dataset, train=False, subset=LIVE_TEST, seed=0)
    return train_x, test_x, test_y


def live_model(settings: dict[str, Any], state_dict: dict[str, torch.Tensor] | None = None):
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


def live_tab(manifest: dict[str, Any] | None) -> None:
    st.markdown(
        f"Train a small convolutional model on a {LIVE_TRAIN:,}-image subset, on the server CPU, "
        "for a fixed time budget. Watch β act on the loss. Nothing is saved."
    )
    c = st.columns([1.3, 1.2, 1.2, 1, 1.2])
    dataset = c[0].segmented_control(
        "Dataset", LIVE_DATASETS, default="mnist", required=True, format_func=title, key="live-ds"
    )
    kind = c[1].segmented_control(
        "Model",
        MODEL_KINDS,
        default="betavae",
        required=True,
        format_func=KIND_LABEL.get,
        key="live-kind",
    )
    beta = c[2].select_slider(
        "β",
        LIVE_BETAS,
        value=4,
        disabled=kind != "betavae",
        key="live-beta",
        help="Only the β-VAE uses it; the VAE and σ-VAE use β = 1.",
    )
    latent = c[3].select_slider("Latent dim", (2, 4, 8, 16), value=2, key="live-latent")
    budget = c[4].slider("Time budget (s)", 10, LIVE_MAX_BUDGET_S, 30, 5, key="live-budget")
    settings = {
        "dataset": dataset,
        "kind": kind,
        "beta": float(beta) if kind == "betavae" else 1.0,
        "latent": int(latent),
        "budget": int(min(budget, LIVE_MAX_BUDGET_S)),
    }
    b1, b2, _ = st.columns([1, 1, 6])
    start = b1.button("Train", type="primary", key="live-train")
    # Any click reruns the script, which interrupts a running training loop; partial results stay.
    b2.button("Stop", key="live-stop")

    slots = live_slots()
    if start:
        run_live(settings, slots, manifest)
    elif "live" in st.session_state:
        state = st.session_state["live"]
        if state["status"] == "running":
            state["status"] = "stopped"
        render_live(state, slots, manifest, final=True)


def live_slots() -> dict[str, Any]:
    status = st.empty()
    progress = st.empty()
    chart, images = st.columns([3, 2])
    return {
        "status": status,
        "progress": progress,
        "chart": chart.empty(),
        "recon": images.empty(),
        "samples": images.empty(),
        "compare": st.container(),
    }


def run_live(
    settings: dict[str, Any], slots: dict[str, Any], manifest: dict[str, Any] | None
) -> None:
    try:
        with st.spinner(f"Loading {title(settings['dataset'])} (downloaded on first use)…"):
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
        slots["progress"].progress(
            min(p.elapsed_s / settings["budget"], 1.0),
            text=f"step {p.step} · epoch {p.epoch} · {p.elapsed_s:.0f} / {settings['budget']} s",
        )
        render_chart(state, slots)
        if p.step - last_image_step[0] >= 200:
            last_image_step[0] = p.step
            was_training = p.model.training
            p.model.eval()
            render_images(p.model, slots, p.step)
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
        slots["status"].error(f"Training diverged: {exc}")
        return
    state.update(
        status="done",
        history=result.history,
        step_losses=result.step_losses,
        steps=result.steps,
        elapsed=result.train_time_s,
        state_dict={k: v.detach().clone() for k, v in result.model.state_dict().items()},
    )
    render_live(state, slots, manifest, final=True)


def render_chart(state: dict[str, Any], slots: dict[str, Any]) -> None:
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
        x_title="step",
        test_x=history.get("step"),
    )
    slots["chart"].plotly_chart(
        fig, theme=None, key=f"live-chart-{state['steps']}-{len(history.get('step', []))}"
    )


def render_images(model: torch.nn.Module, slots: dict[str, Any], step: int) -> None:
    _, test_x, _ = live_data(st.session_state["live"]["settings"]["dataset"])
    originals = test_x[:8]
    recon = reconstruct(model, originals)
    slots["recon"].image(
        grid_image(torch.cat([originals, recon]), nrow=8),
        caption=f"Test images and reconstructions, step {step}.",
        width="stretch",
    )


def render_live(
    state: dict[str, Any], slots: dict[str, Any], manifest: dict[str, Any] | None, final: bool
) -> None:
    settings = state["settings"]
    history = state["history"]
    label = KIND_LABEL[settings["kind"]]
    if settings["kind"] == "betavae":
        label += f" (β = {fmt_beta(settings['beta'])})"
    message = {
        "done": "Finished",
        "stopped": "Stopped",
        "failed": "Failed",
        "running": "Running",
    }[state["status"]]
    test_part = ""
    if history.get("test_mse"):
        test_part = (
            f" Last test MSE {history['test_mse'][-1]:.4f}, KL {history['test_kl_loss'][-1]:.2f} "
            f"({LIVE_TEST:,} test images)."
        )
    slots["status"].info(
        f"{message}: {label} on {title(settings['dataset'])}, latent dim {settings['latent']}, "
        f"{state['steps']} steps in {state['elapsed']:.0f} s.{test_part}"
    )
    slots["progress"].empty()
    render_chart(state, slots)
    if state["state_dict"] is None:
        return
    model = live_model(settings, state["state_dict"])
    render_images(model, slots, state["steps"])
    z = torch.randn(16, settings["latent"], generator=torch.Generator().manual_seed(0))
    slots["samples"].image(
        grid_image(decode(model, z), nrow=8), caption="16 samples from the prior.", width="stretch"
    )
    if final and manifest is not None:
        compare_with_pretrained(settings, model, slots, manifest)


def compare_with_pretrained(
    settings: dict[str, Any],
    model: torch.nn.Module,
    slots: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    name = find_model(
        manifest,
        dataset=settings["dataset"],
        kind=settings["kind"],
        latent_dim=settings["latent"],
        beta=settings["beta"],
    )
    with slots["compare"]:
        if name is None:
            st.caption("No pretrained model with these settings to compare with.")
            return
        try:
            pretrained_model = pt.cached_model(name)
        except pt.PretrainedUnavailable as exc:
            st.caption(f"Pretrained model {name} unavailable: {exc}")
            return
        _, test_x, _ = live_data(settings["dataset"])
        originals = test_x[:8]
        st.markdown(f"**Same settings, pretrained on the full training set** (`{name}`)")
        st.image(
            grid_image(
                torch.cat(
                    [
                        originals,
                        reconstruct(model, originals),
                        reconstruct(pretrained_model, originals),
                    ]
                ),
                nrow=8,
            ),
            caption="Input, live model, pretrained model.",
            width=640,
        )
        m = manifest["models"][name]["metrics"]
        st.caption(
            f"Pretrained: test MSE {m['test_mse']:.4f}, KL {m['test_kl_loss']:.2f} "
            f"on the full test set, {m['epochs_run']} epochs in "
            f"{m['train_time_s'] / 60:.1f} min on {m['device']}."
        )


# ---------------------------------------------------------------------------- page


header()
tab_pretrained, tab_live = st.tabs(["Pretrained models", "Live training"], key="main-tabs")
with tab_pretrained:
    manifest = pretrained_tab()
with tab_live:
    live_tab(manifest)

st.divider()
st.caption(
    "Lylian Challier and Mohamed Amine Grini · MIT License · "
    "[GitHub repository](https://github.com/LylianChallier/VAEs) · "
    f"Pretrained models: {pt.source_label()}"
)
