"""Home: what a VAE does, in one example, then new images on demand and the tour."""

from __future__ import annotations

import numpy as np
import streamlit as st
import torch

from vae_explorer import ui
from vae_explorer.data import to_float

# β = 4 gives the cleanest random samples of the grid (a tidier map, see the trade-off page).
IMAGINE = {
    "mnist": ("betavae", 16, 4.0),
    "fashion-mnist": ("betavae", 16, 4.0),
    "cifar10": ("betavae", 128, 4.0),
}

manifest = ui.manifest()

ui.title(
    "What does an AI keep from an image?",
    "This AI is a <b>variational autoencoder</b> (VAE). It squeezes each image into a few "
    "numbers, its <i>code</i>, then draws the image again from that code alone. To do this "
    "well, it arranges the codes on a map where similar images sit side by side. Pick any "
    "point of that map, and it draws something new.",
)


@st.fragment
def example() -> None:
    """One test digit, its two-number code, and the drawing made from the code."""
    name = ui.find(manifest, "mnist", "vae", 2)
    model = ui.model(name)
    test = ui.test_images("mnist")
    # One image per digit, the best redrawn of its class: with only two numbers some digits
    # come back as another digit, which is a poor first example.
    error = ui.reconstruction_error(model, test["images"])
    order = [
        ui.class_rows(test["labels"], c, error)[0]
        for c in (0, 3, 6, 2, 7, 5, 8, 1, 4, 9)
        if (test["labels"] == c).any()
    ]
    key = "home-example"
    if key not in st.session_state:
        st.session_state[key] = 0
    i = order[st.session_state[key] % len(order)]
    code = ui.encode(model, test["images"][[i]])[0]
    redrawn = ui.decode(model, code[None])[0]

    cols = st.columns([1, 0.6, 1, 0.6, 1], vertical_alignment="center")
    cols[0].image(ui.big(test["images"][i], scale=5), caption="an image", width="stretch")
    cols[1].markdown("<div style='text-align:center'>encoder<br>→</div>", unsafe_allow_html=True)
    cols[2].markdown(
        f"<div style='text-align:center;font-size:1.6rem;font-family:monospace'>"
        f"{code[0]:+.2f}<br>{code[1]:+.2f}</div>"
        "<div style='text-align:center;opacity:0.7'>its code: 2 numbers</div>",
        unsafe_allow_html=True,
    )
    cols[3].markdown("<div style='text-align:center'>decoder<br>→</div>", unsafe_allow_html=True)
    cols[4].image(ui.big(redrawn, scale=5), caption="drawn from the code", width="stretch")
    if st.button("Another image", icon="🔁", key="home-another"):
        st.session_state[key] += 1
        st.rerun(scope="fragment")


example()
st.caption(
    "Two numbers cannot hold every pixel, so the drawing is a bit blurry: the AI keeps the "
    "gist (which digit, its slant, its thickness) and drops the details."
)

st.subheader("✨ Imagine new images")


@st.fragment
def imagine() -> None:
    datasets = [d for d in IMAGINE if ui.find(manifest, d, *IMAGINE[d])]
    if not datasets:
        st.info("No model for this part in the pretrained set.")
        return
    dataset = ui.dataset_choice(datasets, key="home-imagine-ds")
    seed_key = "home-imagine-seed"
    if st.button("Imagine 16 new images", icon="✨", type="primary", key="home-imagine-btn"):
        st.session_state[seed_key] = int(np.random.default_rng().integers(1 << 31))
    seed = st.session_state.get(seed_key, 0)
    model = ui.model(ui.find(manifest, dataset, *IMAGINE[dataset]))
    st.image(ui.grid(ui.samples(model, 16, seed), nrow=8, scale=3), width="stretch")
    noun = {"mnist": "digits", "fashion-mnist": "clothes", "cifar10": "photos"}[dataset]
    note = (
        " Photos are much harder than digits: a model this small only gets blurry shapes "
        "and colours."
        if dataset == "cifar10"
        else ""
    )
    st.caption(
        f"None of these {noun} exist: each one is drawn from a random point of the map.{note}"
    )


imagine()

st.subheader("🧭 Take the tour")


MORPH_PAIRS = ((0, 1), (2, 7), (3, 7))
TRADEOFF = (("betavae", 0.5), ("vae", 1.0), ("betavae", 4.0), ("betavae", 10.0), ("sigmavae", 1.0))


def thumbnails() -> dict[str, torch.Tensor]:
    """Previews for the tour cards, three rows of six images each (milliseconds to decode)."""
    out = {}
    m2 = ui.model(ui.find(manifest, "mnist", "vae", 2))
    ys, xs = torch.linspace(1.5, -1.5, 3), torch.linspace(-2.5, 2.5, 6)
    zy, zx = torch.meshgrid(ys, xs, indexing="ij")
    out["map"] = ui.decode(m2, torch.stack([zx.flatten(), zy.flatten()], 1))

    test = ui.test_images("mnist")
    labels = test["labels"]
    error = ui.reconstruction_error(m2, test["images"])
    t = torch.linspace(0, 1, 6)[:, None]
    rows = []
    for a, b in MORPH_PAIRS:
        ra, rb = ui.class_rows(labels, a, error), ui.class_rows(labels, b, error)
        if ra and rb:
            mu = ui.encode(m2, test["images"][[ra[0], rb[0]]])
            rows.append(ui.decode(m2, mu[0] + t * (mu[1] - mu[0])))
    if rows:
        out["morph"] = torch.cat(rows)

    names = [ui.find(manifest, "mnist", kind, 16, beta) for kind, beta in TRADEOFF]
    if all(names):
        picks = [ui.class_rows(labels, c)[0] for c in (2, 5, 8) if (labels == c).any()]
        originals = test["images"][picks]
        columns = [to_float(originals)] + [ui.reconstruct(ui.model(n), originals) for n in names]
        out["tradeoff"] = torch.stack(columns, dim=1).flatten(0, 1)
    return out


previews = thumbnails()
cards = [
    ("map", "The map", "🗺️", "Every image as a dot. Click one to see what the AI draws there."),
    ("morph", "Morphing", "🎞️", "Turn a 0 into a 1 and see every digit it passes through."),
    (
        "tradeoff",
        "The trade-off",
        "⚖️",
        "One knob, β: sharp copies or a tidy map. Left to right: the image, then β = 0.5, 1, "
        "4, 10 and the σ-VAE.",
    ),
]
cols = st.columns(3)
for col, (key, label, icon, text) in zip(cols, cards, strict=True):
    with col.container(border=True, height="stretch"):
        if key in previews:
            st.image(ui.grid(previews[key], nrow=6, scale=2), width="stretch")
        st.page_link(ui.PAGES[key], label=f"**{label}** →", icon=icon)
        st.caption(text)

st.html("<br>")
left, right = st.columns(2)
left.page_link(ui.PAGES["train"], label="Then train one yourself, in 30 seconds", icon="🏋️")
right.page_link(ui.PAGES["how"], label="Or read how it works, with the maths", icon="📖")
