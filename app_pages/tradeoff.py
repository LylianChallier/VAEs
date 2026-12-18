"""The trade-off: one knob, β, between faithful copies and a tidy latent map."""

from __future__ import annotations

from typing import Any

import streamlit as st
import torch

from vae_explorer import pretrained as pt
from vae_explorer import ui
from vae_explorer.data import get_info, to_float
from vae_explorer.viz import latent_figure, tradeoff_figure

BETAS = (0.5, 1.0, 4.0, 10.0)
HIGHLIGHT = {"mnist": [0, 1, 7], "fashion-mnist": [1, 5, 8]}
SAY = {
    0.5: "Sharp copies, but a patchy map: some new images come out odd.",
    1.0: "The standard VAE: a balance between the two goals.",
    4.0: "Blurrier copies, a tidier map: new images look cleaner but plainer.",
    10.0: "Very blurry copies: the map is tidy, but the AI forgets details, even the class.",
}

manifest = ui.manifest()


def entry(dataset: str, kind: str, latent: int, beta: float = 1.0) -> tuple[str, dict[str, Any]]:
    k = "vae" if kind != "sigmavae" and beta == 1.0 else kind
    name = ui.find(manifest, dataset, k, latent, beta)
    return name, manifest["models"].get(name, {}) if name else {}


datasets = [
    d
    for d in ("mnist", "fashion-mnist")
    if all(entry(d, "betavae", z, b)[0] for z in (2, 16) for b in BETAS)
]
if not datasets:
    st.info("The β sweep is not in the pretrained set.")
    st.stop()

ui.title(
    "⚖️ The trade-off",
    "The AI has two goals that pull against each other: <b>redraw each image faithfully</b>, "
    "and <b>keep its map tidy</b> (codes packed around the centre, with no empty gaps, so "
    "that any point gives a sensible image). One knob, called <b>β</b>, sets the balance.",
)


@st.fragment
def tradeoff() -> None:
    dataset = ui.dataset_choice(datasets, key="trade-ds")
    info = get_info(dataset)
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    auto = c2.toggle(
        "Let the AI choose",
        key="trade-auto",
        help="The σ-VAE sets the balance by itself during training.",
    )
    beta = c1.select_slider(
        "β: ← faithful copies · tidy map →",
        BETAS,
        value=1.0,
        format_func=lambda b: f"{b:g}",
        disabled=auto,
        key="trade-beta",
    )
    kind = "sigmavae" if auto else "betavae"
    name16, e16 = entry(dataset, kind, 16, beta if not auto else 1.0)
    name2, _ = entry(dataset, kind, 2, beta if not auto else 1.0)
    if not name16 or not name2:
        st.info("This setting is not in the pretrained set.")
        return
    if auto:
        st.markdown(
            "**The σ-VAE** measures its own reconstruction error and sets the balance from it. "
            "It ends up with sharp copies, close to the smallest β, without any tuning."
        )
    else:
        st.markdown(f"**β = {beta:g}.** {SAY[beta]}")

    test = ui.test_images(dataset)
    model16 = ui.model(name16)
    originals = test["images"][:8]
    copies = ui.reconstruct(model16, originals)
    st.markdown("##### Copies")
    st.image(ui.grid(torch.cat([to_float(originals), copies]), nrow=8, scale=3), width="stretch")
    st.caption("Top: test images. Bottom: what the AI redraws from their codes.")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("##### New images")
        st.image(ui.grid(ui.samples(model16, 16, seed=0), nrow=4, scale=3), width="stretch")
        st.caption("Drawn from the same 16 random points at every setting.")
    with right:
        st.markdown("##### The map")
        lat = pt.cached_latents(name2)
        st.plotly_chart(
            latent_figure(
                lat["mu"],
                lat["labels"],
                info.classes,
                highlight=HIGHLIGHT.get(dataset, [0, 1, 2]),
                axis_titles=("", ""),
                height=330,
                dark=ui.is_dark(),
                equal_aspect=True,
            ),
            theme=None,
            key=f"trade-map-{dataset}",
            config={"displayModeBar": False},
        )
        st.caption("The 2-number version of the same model.")

    st.markdown("##### The balance, in numbers")
    sweep = [entry(dataset, "betavae", 16, b)[1]["metrics"] for b in BETAS]
    sigma = entry(dataset, "sigmavae", 16)[1].get("metrics")
    m = e16["metrics"]
    st.plotly_chart(
        tradeoff_figure(
            [s["test_kl_loss"] for s in sweep],
            [s["test_mse"] for s in sweep],
            [f"β={b:g}" for b in BETAS],
            sigma=(sigma["test_kl_loss"], sigma["test_mse"]) if sigma else None,
            current=(m["test_kl_loss"], m["test_mse"]),
            height=330,
            dark=ui.is_dark(),
        ),
        theme=None,
        key=f"trade-curve-{dataset}",
        config={"displayModeBar": False},
    )
    st.caption(
        "Each point is one model (16-number code), measured on the 10,000 test images. Going "
        "left, the code keeps less information, so the map is tidier and the copies get worse."
    )


tradeoff()

with st.expander("All settings side by side", icon="👀"):
    dataset = st.session_state.get("trade-ds", datasets[0])
    test = ui.test_images(dataset)
    rows = [
        ui.reconstruct(ui.model(entry(dataset, "betavae", 16, b)[0]), test["images"][:8])
        for b in BETAS
    ]
    sname = entry(dataset, "sigmavae", 16)[0]
    labels = [f"β = {b:g}" for b in BETAS]
    if sname:
        rows.append(ui.reconstruct(ui.model(sname), test["images"][:8]))
        labels.append("σ-VAE")
    for label, row in zip(labels, rows, strict=True):
        a, b = st.columns([1, 6], vertical_alignment="center")
        a.markdown(f"**{label}**")
        b.image(ui.grid(row, nrow=8, scale=2), width="stretch")

with ui.curious():
    st.markdown("The loss of a β-VAE, per image:")
    st.latex(
        r"\underbrace{\|x - \hat x\|^2}_{\text{copy error}}"
        r" + \beta\,\underbrace{\mathrm{KL}\big(q(z|x)\,\|\,\mathcal{N}(0, I)\big)}"
        r"_{\text{untidiness}}"
    )
    st.markdown(
        "- The KL term measures how far each image's code distribution is from the standard "
        "normal N(0, I), in nats: it is the information the code keeps about the image.\n"
        "- A larger β makes information more expensive, so the codes keep less detail.\n"
        "- The squared error is the log-likelihood of a Gaussian decoder with a fixed variance "
        "σ² = β/2: choosing β is choosing how much pixel noise the model tolerates.\n"
        "- The σ-VAE (Rybkin et al., 2021) estimates σ² as the mean squared error at each "
        "step, so the balance tightens as the copies improve."
    )
    dataset = st.session_state.get("trade-ds", datasets[0])
    table = []
    for kind, b in [("betavae", b) for b in BETAS] + [("sigmavae", 1.0)]:
        name, e = entry(dataset, kind, 16, b)
        if not name:
            continue
        m = e["metrics"]
        table.append(
            {
                "model": "σ-VAE" if kind == "sigmavae" else f"β = {b:g}",
                "test MSE": m["test_mse"],
                "test KL (nats)": m["test_kl_loss"],
                "epochs": m["epochs_run"],
            }
        )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "test MSE": st.column_config.NumberColumn(format="%.4f"),
            "test KL (nats)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption("16-number code, 10,000 test images, pixels in [0, 1] for the MSE.")

ui.next_link("train", "Train it", "🏋️")
