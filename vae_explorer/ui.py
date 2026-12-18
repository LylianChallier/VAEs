"""Shared pieces of the Streamlit pages: model loading, decoding, labels, layout and footer.

The pages live in `app_pages/` and `app.py` wires them into a top navigation bar. Every page
loads its models through the cached loaders of `vae_explorer.pretrained`, so a model is
downloaded and built once per server process.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import streamlit as st
import torch
from PIL import Image

from vae_explorer import pretrained as pt
from vae_explorer.data import to_float
from vae_explorer.viz import grid_image, single_image

REPO_URL = "https://github.com/LylianChallier/VAEs"

PAGES = {
    "home": "app_pages/home.py",
    "map": "app_pages/latent_map.py",
    "morph": "app_pages/morph.py",
    "tradeoff": "app_pages/tradeoff.py",
    "train": "app_pages/train.py",
    "how": "app_pages/how.py",
}
DATASET_LABEL = {"mnist": "✏️ Digits", "fashion-mnist": "👕 Clothes", "cifar10": "🖼️ Photos"}

CSS = """
<style>
/* A centred column as wide as al-folio's content (930 px), with room under the top bar. */
[data-testid="stMainBlockContainer"] { max-width: 980px; padding-top: 4.5rem; }
/* Pixel art stays crisp when the browser rescales it. */
[data-testid="stImage"] img { image-rendering: pixelated; }
/* Lead paragraph under each page title. */
.lead { font-size: 1.12rem; line-height: 1.6; opacity: 0.85; margin-bottom: 0.5rem; }
</style>
"""


def _available_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def setup() -> None:
    """Thread count and page CSS; call once per run, before the pages."""
    torch.set_num_threads(_available_cores())
    st.html(CSS)


def is_dark() -> bool:
    """Whether the viewer uses the dark theme (light when unknown)."""
    try:
        return st.context.theme.type == "dark"
    except AttributeError:
        return False


# ---------------------------------------------------------------------------- text and layout


def title(text: str, lead: str) -> None:
    """Page title and a short lead paragraph in plain words."""
    st.title(text)
    st.html(f'<p class="lead">{lead}</p>')


def curious() -> Any:
    """Expander for the technical details, closed by default."""
    return st.expander("For the curious", icon="🔬")


def next_link(key: str, label: str, icon: str) -> None:
    st.divider()
    st.page_link(PAGES[key], label=f"Next: **{label}** →", icon=icon)


def footer() -> None:
    st.html("<br>")
    st.caption(
        f"Lylian Challier and Mohamed Amine Grini · MIT License · "
        f"[Code on GitHub]({REPO_URL}) · "
        f"[Models on Hugging Face](https://huggingface.co/{pt.repo_id()})"
    )


def dataset_choice(options: list[str], key: str, label: str = "Images") -> str:
    return st.segmented_control(
        label,
        options,
        default=options[0],
        required=True,
        format_func=DATASET_LABEL.get,
        key=key,
    )


# ---------------------------------------------------------------------------- models


def manifest() -> dict[str, Any]:
    """The pretrained manifest, or a friendly message and stop when it cannot be loaded."""
    try:
        with st.spinner("Loading the pretrained models…"):
            return pt.cached_manifest()
    except (pt.PretrainedUnavailable, pt.ManifestError) as exc:
        st.warning(
            f"The pretrained models are unavailable right now ({exc}). "
            "The *Train it* page still works."
        )
        st.stop()


def find(
    manifest: dict[str, Any], dataset: str, kind: str, latent_dim: int, beta: float = 1.0
) -> str | None:
    """Name of the pretrained model with these settings, if it exists."""
    for name, entry in manifest["models"].items():
        if (
            entry["dataset"] == dataset
            and entry["kind"] == kind
            and entry["latent_dim"] == latent_dim
            and entry["beta"] == beta
        ):
            return name
    return None


def model(name: str | None) -> torch.nn.Module:
    """A cached pretrained model, or an error message and stop."""
    if name is None:
        st.error("This model is not in the pretrained set.")
        st.stop()
    try:
        with st.spinner("Loading the model…"):
            return pt.cached_model(name)
    except pt.PretrainedUnavailable as exc:
        st.error(f"Could not load {name}: {exc}")
        st.stop()


def test_images(dataset: str) -> dict[str, np.ndarray]:
    try:
        return pt.cached_test_images(dataset)
    except pt.PretrainedUnavailable as exc:
        st.error(f"Could not load the test images: {exc}")
        st.stop()


@torch.inference_mode()
def decode(model: torch.nn.Module, z: torch.Tensor) -> torch.Tensor:
    return model.decode(z.float())


@torch.inference_mode()
def encode(model: torch.nn.Module, images_uint8: np.ndarray) -> torch.Tensor:
    """Posterior means of uint8 images [N, H, W, C]."""
    return model.encode(to_float(images_uint8))[0]


@torch.inference_mode()
def reconstruct(model: torch.nn.Module, images_uint8: np.ndarray) -> torch.Tensor:
    """Decode the posterior mean (deterministic reconstruction)."""
    return model.decode(model.encode(to_float(images_uint8))[0])


def samples(model: torch.nn.Module, n: int, seed: int) -> torch.Tensor:
    z = torch.randn(n, model.latent_dim, generator=torch.Generator().manual_seed(seed))
    return decode(model, z)


def grid(images: torch.Tensor | np.ndarray, nrow: int, scale: int = 3) -> Image.Image:
    """Image grid with transparent gutters, for both themes."""
    return grid_image(images, nrow=nrow, scale=scale, padding=2, transparent=True)


def big(image: torch.Tensor | np.ndarray, scale: int = 8) -> Image.Image:
    return single_image(image, scale=scale)


def reconstruction_error(model: torch.nn.Module, images_uint8: np.ndarray) -> np.ndarray:
    """Per-image MSE of the reconstructions."""
    x = to_float(images_uint8)
    return (reconstruct(model, images_uint8) - x).pow(2).mean(dim=(1, 2, 3)).numpy()


def class_rows(labels: np.ndarray, cls: int, error: np.ndarray | None = None) -> list[int]:
    """Rows of class `cls`, best reconstructed first when `error` is given."""
    rows = np.flatnonzero(labels == cls)
    if error is not None:
        rows = rows[np.argsort(error[rows], kind="stable")]
    return [int(r) for r in rows]
