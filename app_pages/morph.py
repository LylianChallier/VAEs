"""Morphing: a straight walk on the latent map between two test images, decoded at each step."""

from __future__ import annotations

import io

import numpy as np
import streamlit as st
import torch

from vae_explorer import pretrained as pt
from vae_explorer import ui
from vae_explorer.data import get_info
from vae_explorer.viz import latent_figure

DEFAULT_PAIR = {"mnist": (0, 1), "fashion-mnist": (1, 2)}  # 0 → 1, trouser → pullover
FRAMES = 24
STRIP = 9

manifest = ui.manifest()
datasets = [d for d in ("mnist", "fashion-mnist") if ui.find(manifest, d, "vae", 2)]
if not datasets:
    st.info("No 2-D model in the pretrained set.")
    st.stop()

ui.title(
    "🎞️ Morphing",
    "Pick two images. The AI finds their codes on the map and walks in a straight line from "
    "one to the other, drawing what it sees at every step. None of the images in between "
    "exist in the data: the AI makes them up.",
)


def gif(frames: torch.Tensor, scale: int = 8) -> bytes:
    """A looping back-and-forth animation, pausing on both ends."""
    images = [ui.big(f, scale=scale) for f in frames]
    sequence = images + images[-2:0:-1]
    durations = [600] + [70] * (len(images) - 2) + [600] + [70] * (len(images) - 2)
    buf = io.BytesIO()
    sequence[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=sequence[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    return buf.getvalue()


@st.fragment
def morph() -> None:
    dataset = ui.dataset_choice(datasets, key="morph-ds")
    info = get_info(dataset)
    name = ui.find(manifest, dataset, "vae", 2)
    model = ui.model(name)
    test = ui.test_images(dataset)
    present = [c for c in range(len(info.classes)) if (test["labels"] == c).any()]
    start_default, end_default = DEFAULT_PAIR.get(dataset, (present[0], present[-1]))

    c1, c2 = st.columns(2)
    start_cls = c1.pills(
        "From",
        present,
        default=start_default if start_default in present else present[0],
        format_func=lambda i: info.classes[i],
        key=f"morph-from-{dataset}",
    )
    end_cls = c2.pills(
        "To",
        present,
        default=end_default if end_default in present else present[-1],
        format_func=lambda i: info.classes[i],
        key=f"morph-to-{dataset}",
    )
    if start_cls is None or end_cls is None:
        st.info("Pick a start and an end.")
        return
    nth_key = f"morph-nth-{dataset}"
    nth = st.session_state.get(nth_key, 0)
    error = ui.reconstruction_error(model, test["images"])
    rows_a = ui.class_rows(test["labels"], start_cls, error)
    rows_b = ui.class_rows(test["labels"], end_cls, error)
    a = rows_a[nth % len(rows_a)]
    b = rows_b[(nth + (start_cls == end_cls)) % len(rows_b)]

    mu = ui.encode(model, test["images"][[a, b]])
    t = torch.linspace(0, 1, FRAMES)[:, None]
    path = mu[0] + t * (mu[1] - mu[0])
    frames = ui.decode(model, path)

    mode = st.segmented_control(
        "View",
        ["▶ Play", "✋ Step by step"],
        default="▶ Play",
        required=True,
        label_visibility="collapsed",
        key="morph-mode",
    )
    left, right = st.columns([1, 1.25], gap="medium", vertical_alignment="center")
    marker = None
    with left:
        if mode == "▶ Play":
            st.image(gif(frames), width="stretch")
        else:
            step = st.slider("Step", 0, FRAMES - 1, FRAMES // 2, key="morph-step")
            st.image(ui.big(frames[step], scale=8), width="stretch")
            marker = path[step].numpy()
    with right:
        lat = pt.cached_latents(name)
        st.plotly_chart(
            latent_figure(
                lat["mu"],
                lat["labels"],
                info.classes,
                highlight=sorted({start_cls, end_cls}),
                axis_titles=("code, number 1", "code, number 2"),
                height=380,
                dark=ui.is_dark(),
                path=mu.numpy(),
                marker=marker,
                equal_aspect=True,
            ),
            theme=None,
            key=f"morph-map-{dataset}",
            config={"displayModeBar": False, "scrollZoom": True},
        )
        st.caption("The line is the walk on the map, from one code to the other.")

    keep = np.linspace(0, FRAMES - 1, STRIP).round().astype(int)
    st.image(ui.grid(frames[keep], nrow=STRIP, scale=3), width="stretch")
    st.caption(
        f"{STRIP} steps of the walk, from a {info.classes[start_cls]} to a "
        f"{info.classes[end_cls]}. Each one is a smooth change of the previous one."
    )
    if st.button("Other examples of these two", icon="🎲", key="morph-other"):
        st.session_state[nth_key] = nth + 1
        st.rerun(scope="fragment")


morph()

with ui.curious():
    st.markdown(
        "The two images are encoded to their posterior means $\\mu_a$ and $\\mu_b$; the "
        "decoder then draws $z_t = (1-t)\\,\\mu_a + t\\,\\mu_b$ for $t$ from 0 to 1. The "
        "transition is smooth because the KL term of the loss keeps the codes packed around "
        "the origin, without holes between classes. A plain autoencoder (no KL term) gives "
        "no such guarantee: halfway between two codes it can draw anything. The model here "
        "has a 2-dimensional code so that the walk can be drawn exactly on the map."
    )

ui.next_link("tradeoff", "The trade-off", "⚖️")
