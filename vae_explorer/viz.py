"""Image grids and Plotly figures with one consistent style.

Colours come from a colourblind-checked categorical palette. A scatter plot can only keep three
categorical hues apart for every reader, so the latent map colours at most three highlighted
classes and draws the others in grey (the class of any point is in its hover label).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
import torch
from PIL import Image
from torchvision.utils import make_grid

from vae_explorer.data import to_uint8

SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3
MUTED = "#c2c2c2"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MAX_HIGHLIGHT = len(SERIES)


# ---------------------------------------------------------------------------- images


def grid_image(
    images: torch.Tensor | np.ndarray, nrow: int, scale: int = 2, padding: int = 2
) -> Image.Image:
    """Tile images into one PIL image, upscaled with nearest-neighbour for crisp pixels.

    `images` is either float [N, C, H, W] in [-1, 1] or uint8 [N, H, W, C].
    """
    if isinstance(images, np.ndarray):
        if images.dtype != np.uint8:
            raise TypeError("numpy images must be uint8 [N, H, W, C]")
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div(255)
    else:
        x = images.detach().float().cpu().clamp(-1, 1).add(1).div(2)
    grid = make_grid(x, nrow=nrow, padding=padding, pad_value=1.0)
    array = to_uint8(grid.unsqueeze(0) * 2 - 1)[0]
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    img = Image.fromarray(array)
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    return img


def single_image(image: torch.Tensor | np.ndarray, scale: int = 6) -> Image.Image:
    """One image ([C, H, W] float or [H, W, C] uint8) as an upscaled PIL image."""
    batch = image[None] if isinstance(image, np.ndarray) else image.unsqueeze(0)
    return grid_image(batch, nrow=1, scale=scale, padding=0)


# ---------------------------------------------------------------------------- figures


def _layout(fig: go.Figure, height: int, x_title: str, y_title: str) -> go.Figure:
    axis = dict(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        linecolor=MUTED,
        tickfont=dict(color=INK_2, size=12),
        title_font=dict(color=INK_2, size=13),
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=INK_2)),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(title_text=x_title, **axis)
    fig.update_yaxes(title_text=y_title, **axis)
    return fig


def latent_figure(
    points: np.ndarray,
    labels: np.ndarray,
    classes: Sequence[str],
    highlight: Sequence[int] = (),
    selected: int | None = None,
    axis_titles: tuple[str, str] = ("z₁", "z₂"),
    height: int = 480,
) -> go.Figure:
    """Scatter of 2-D latent points. `customdata` holds each point's row in `points`.

    At most three `highlight` classes get a colour; the others are grey.
    """
    highlight = list(highlight)[:MAX_HIGHLIGHT]
    rows = np.arange(len(points))
    names = np.asarray(classes)[labels]
    fig = go.Figure()
    rest = ~np.isin(labels, highlight)
    fig.add_trace(
        go.Scattergl(
            x=points[rest, 0],
            y=points[rest, 1],
            mode="markers",
            name="other classes" if highlight else "test images",
            marker=dict(size=5, color=MUTED, opacity=0.55),
            customdata=rows[rest],
            text=names[rest],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    for slot, cls in enumerate(highlight):
        mask = labels == cls
        fig.add_trace(
            go.Scattergl(
                x=points[mask, 0],
                y=points[mask, 1],
                mode="markers",
                name=str(classes[cls]),
                marker=dict(size=6, color=SERIES[slot], opacity=0.85),
                customdata=rows[mask],
                text=names[mask],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    if selected is not None:
        fig.add_trace(
            go.Scatter(
                x=[points[selected, 0]],
                y=[points[selected, 1]],
                mode="markers",
                name="selected",
                marker=dict(size=14, color="rgba(0,0,0,0)", line=dict(color=INK, width=2)),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(dragmode="pan", clickmode="event+select")
    return _layout(fig, height, *axis_titles)


def loss_figure(
    x: Sequence[float],
    train: Sequence[float],
    test: Sequence[float] | None = None,
    x_title: str = "epoch",
    test_x: Sequence[float] | None = None,
    height: int = 320,
) -> go.Figure:
    """Train (and test) loss curves on one axis."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(x),
            y=list(train),
            mode="lines",
            name="train",
            line=dict(color=SERIES[0], width=2),
        )
    )
    if test is not None and len(test):
        fig.add_trace(
            go.Scatter(
                x=list(test_x if test_x is not None else x),
                y=list(test),
                mode="lines+markers",
                name="test",
                line=dict(color=SERIES[1], width=2),
                marker=dict(size=8),
            )
        )
    fig.update_layout(hovermode="x unified")
    return _layout(fig, height, x_title, "loss per image")
