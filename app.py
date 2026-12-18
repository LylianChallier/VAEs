# ---------------------------------------------------------
# Copyright (c) 2026 Lylian Challier
# Licensed under the MIT License.
# Original project: https://github.com/LylianChallier/VAEs
# ---------------------------------------------------------

"""Variational Autoencoder Explorer (Streamlit entry point).

A guided tour in six pages (`app_pages/`), from a first look at what a VAE does to the maths.
Pretrained models come from the Hugging Face Hub (or a local folder with VAE_PRETRAINED_LOCAL);
the Train it page runs a small capped training on CPU and keeps it in the session only.
"""

from __future__ import annotations

import streamlit as st

from vae_explorer import pretrained as pt  # noqa: F401  first: sets the Hub download timeout
from vae_explorer import ui

st.set_page_config(page_title="VAE Explorer", page_icon="🌌", layout="centered")
ui.setup()

pages = [
    st.Page(ui.PAGES["home"], title="Home", icon="🏠", default=True),
    st.Page(ui.PAGES["map"], title="The map", icon="🗺️", url_path="map"),
    st.Page(ui.PAGES["morph"], title="Morphing", icon="🎞️", url_path="morph"),
    st.Page(ui.PAGES["tradeoff"], title="The trade-off", icon="⚖️", url_path="tradeoff"),
    st.Page(ui.PAGES["train"], title="Train it", icon="🏋️", url_path="train"),
    st.Page(ui.PAGES["how"], title="How it works", icon="📖", url_path="how"),
]
st.navigation(pages, position="top").run()
ui.footer()
