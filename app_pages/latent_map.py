"""The map: the 2-D latent space of the test set, clickable, and the decoder over the plane."""

from __future__ import annotations

import streamlit as st
import torch

from vae_explorer import pretrained as pt
from vae_explorer import ui
from vae_explorer.data import get_info
from vae_explorer.viz import MAX_HIGHLIGHT, latent_figure

DEFAULT_HIGHLIGHT = {"mnist": [0, 1, 7], "fashion-mnist": [1, 5, 8]}  # 0 1 7 / trouser sandal bag

manifest = ui.manifest()
datasets = [d for d in ("mnist", "fashion-mnist") if ui.find(manifest, d, "vae", 2)]
if not datasets:
    st.info("No 2-D model in the pretrained set.")
    st.stop()

ui.title(
    "🗺️ The map",
    "Each dot is one test image, placed at its code (here only 2 numbers, so the code is a "
    "point on a plane). Nobody told the AI which digit is which, yet similar images land "
    "together. <b>Click a dot</b> to see what the AI draws from that point.",
)


@st.fragment
def map_section() -> None:
    dataset = ui.dataset_choice(datasets, key="map-ds")
    info = get_info(dataset)
    name = ui.find(manifest, dataset, "vae", 2)
    model = ui.model(name)
    lat = pt.cached_latents(name)
    points, labels = lat["mu"], lat["labels"]

    highlight = st.multiselect(
        f"Colour up to {MAX_HIGHLIGHT} classes",
        list(range(len(info.classes))),
        default=DEFAULT_HIGHLIGHT.get(dataset, [0, 1, 2]),
        max_selections=MAX_HIGHLIGHT,
        format_func=lambda i: info.classes[i],
        key=f"map-highlight-{dataset}",
    )
    sel_key = f"map-selected-{dataset}"
    selected = st.session_state.get(sel_key)

    chart, side = st.columns([1.9, 1], gap="medium")
    with chart:
        event = st.plotly_chart(
            latent_figure(
                points,
                labels,
                info.classes,
                highlight,
                selected,
                axis_titles=("code, number 1", "code, number 2"),
                height=460,
                dark=ui.is_dark(),
                equal_aspect=True,
            ),
            on_select="rerun",
            selection_mode="points",
            theme=None,
            key=f"map-chart-{dataset}",
            config={"scrollZoom": True, "displaylogo": False, "displayModeBar": False},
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
            st.info("👈 Click a dot on the map.")
        else:
            z = torch.from_numpy(points[selected][None])
            st.image(ui.big(ui.decode(model, z)[0], scale=7), width="stretch")
            st.markdown(
                f"The AI's drawing at this point: a **{info.classes[labels[selected]]}**, "
                f"code ({points[selected][0]:+.2f}, {points[selected][1]:+.2f})."
            )
        st.caption("Drag to move around, scroll to zoom. Hover a dot to see its class.")


map_section()

st.subheader("Everything the AI can draw")


@st.fragment
def everything() -> None:
    dataset = st.session_state.get("map-ds", datasets[0])
    model = ui.model(ui.find(manifest, dataset, "vae", 2))
    n = 12
    span = 3.0
    ys, xs = torch.linspace(span, -span, n), torch.linspace(-span, span, n)
    zy, zx = torch.meshgrid(ys, xs, indexing="ij")
    images = ui.decode(model, torch.stack([zx.flatten(), zy.flatten()], 1))
    left, right = st.columns([1.3, 1], gap="medium", vertical_alignment="center")
    left.image(ui.grid(images, nrow=n, scale=1), width="stretch")
    right.markdown(
        "Here the AI draws a regular grid of points that covers the middle of the map, "
        f"from −{span:g} to {span:g} on each axis. Neighbouring tiles look alike, and one "
        "shape melts into the next: the map has no holes in this region.\n\n"
        "This smoothness is what lets the AI imagine new images, and what makes the "
        "morphing on the next page work."
    )


everything()

with ui.curious():
    st.markdown(
        "- The model is a VAE (β = 1) with a **2-dimensional latent space**, trained on the "
        "60,000 training images. Each dot is the posterior mean μ(x) of one of the 10,000 test "
        "images.\n"
        "- Training pushes the codes towards a standard normal distribution N(0, I), which is "
        "why the map is centred on 0 and mostly within ±3.\n"
        "- The colours are not used for training: the classes come out of the data alone.\n"
        "- With 16 dimensions the drawings are sharper, but the map can no longer be shown "
        "as is (see *How it works*)."
    )

ui.next_link("morph", "Morphing", "🎞️")
