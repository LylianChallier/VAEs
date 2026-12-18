"""Image grids and Plotly figures with one consistent style, in light and dark themes.

Colours come from a colourblind-checked categorical palette (checked on the light and the dark
surface). A scatter plot can only keep three categorical hues apart for every reader, so the latent
map colours at most three highlighted classes and draws the others in grey (the class of any point
is in its hover label). Figures have a transparent background so they sit on either theme.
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
FONT = 'Roboto, system-ui, -apple-system, "Segoe UI", sans-serif'
MAX_HIGHLIGHT = len(SERIES)

# Inks per theme: text, secondary text, grid lines, grey points.
_INKS = {
    False: {"ink": INK, "ink_2": INK_2, "grid": GRID, "muted": MUTED},
    True: {"ink": "#e6e6e6", "ink_2": "#a3a3a3", "grid": "#343437", "muted": "#5c5c60"},
}


# ---------------------------------------------------------------------------- images


def grid_image(
    images: torch.Tensor | np.ndarray,
    nrow: int,
    scale: int = 2,
    padding: int = 2,
    transparent: bool = False,
) -> Image.Image:
    """Tile images into one PIL image, upscaled with nearest-neighbour for crisp pixels.

    `images` is either float [N, C, H, W] in [-1, 1] or uint8 [N, H, W, C]. With `transparent`,
    the gutters between images are transparent (RGBA), so the grid sits on any background.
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
    if transparent:
        alpha = make_grid(torch.ones_like(x[:, :1]), nrow=nrow, padding=padding, pad_value=0.0)
        alpha = (alpha[0] * 255).to(torch.uint8).numpy()
        img = Image.fromarray(np.dstack([array, alpha]), mode="RGBA")
    else:
        img = Image.fromarray(array)
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    return img


def single_image(image: torch.Tensor | np.ndarray, scale: int = 6) -> Image.Image:
    """One image ([C, H, W] float or [H, W, C] uint8) as an upscaled PIL image."""
    batch = image[None] if isinstance(image, np.ndarray) else image.unsqueeze(0)
    return grid_image(batch, nrow=1, scale=scale, padding=0)


# ---------------------------------------------------------------------------- figures


def _layout(
    fig: go.Figure, height: int, x_title: str, y_title: str, dark: bool = False
) -> go.Figure:
    c = _INKS[dark]
    axis = dict(
        showgrid=True,
        gridcolor=c["grid"],
        zeroline=False,
        linecolor=c["grid"],
        tickfont=dict(color=c["ink_2"], size=12),
        title_font=dict(color=c["ink_2"], size=13),
    )
    fig.update_layout(
        height=height,
        margin=dict(l=50, r=10, t=36, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=c["ink"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=c["ink_2"])),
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
    dark: bool = False,
    path: np.ndarray | None = None,
    marker: Sequence[float] | None = None,
    equal_aspect: bool = False,
) -> go.Figure:
    """Scatter of 2-D latent points. `customdata` holds each point's row in `points`.

    At most three `highlight` classes get a colour; the others are grey. `path` draws a line
    through the given 2-D points (e.g. an interpolation) and `marker` one position on it.
    Every trace is WebGL: an SVG trace would be drawn under the WebGL points.
    """
    c = _INKS[dark]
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
            marker=dict(size=5, color=c["muted"], opacity=0.55),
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
            go.Scattergl(
                x=[points[selected, 0]],
                y=[points[selected, 1]],
                mode="markers",
                name="selected",
                marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=c["ink"], width=2.5)),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if path is not None:
        fig.add_trace(
            go.Scattergl(
                x=path[:, 0],
                y=path[:, 1],
                mode="lines+markers",
                name="path",
                line=dict(color=c["ink"], width=2),
                marker=dict(size=[10] + [0] * (len(path) - 2) + [10], color=c["ink"]),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if marker is not None:
        fig.add_trace(
            go.Scattergl(
                x=[marker[0]],
                y=[marker[1]],
                mode="markers",
                name="position",
                marker=dict(size=14, color=c["ink"], line=dict(color=SURFACE, width=2)),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_layout(dragmode="pan", clickmode="event+select")
    _layout(fig, height, *axis_titles, dark=dark)
    if equal_aspect:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def loss_figure(
    x: Sequence[float],
    train: Sequence[float],
    test: Sequence[float] | None = None,
    x_title: str = "epoch",
    test_x: Sequence[float] | None = None,
    height: int = 320,
    dark: bool = False,
    y_title: str = "loss per image",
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
    return _layout(fig, height, x_title, y_title, dark=dark)


def tradeoff_figure(
    kl: Sequence[float],
    mse: Sequence[float],
    labels: Sequence[str],
    sigma: tuple[float, float] | None = None,
    current: tuple[float, float] | None = None,
    height: int = 320,
    dark: bool = False,
) -> go.Figure:
    """Test MSE against test KL for a β sweep (one line), the σ-VAE and the current model."""
    c = _INKS[dark]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(kl),
            y=list(mse),
            mode="lines+markers+text",
            name="VAE / β-VAE",
            text=list(labels),
            textposition="top right",
            textfont=dict(color=c["ink_2"], size=12),
            line=dict(color=SERIES[0], width=2),
            marker=dict(size=9),
            hovertemplate="%{text}: KL %{x:.1f}, MSE %{y:.4f}<extra></extra>",
        )
    )
    if sigma is not None:
        fig.add_trace(
            go.Scatter(
                x=[sigma[0]],
                y=[sigma[1]],
                mode="markers+text",
                name="σ-VAE",
                text=["σ-VAE"],
                textposition="top left",
                textfont=dict(color=c["ink_2"], size=12),
                marker=dict(size=11, symbol="diamond", color=SERIES[1]),
                hovertemplate="σ-VAE: KL %{x:.1f}, MSE %{y:.4f}<extra></extra>",
            )
        )
    if current is not None:
        fig.add_trace(
            go.Scatter(
                x=[current[0]],
                y=[current[1]],
                mode="markers",
                name="shown above",
                marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=c["ink"], width=2.5)),
                hoverinfo="skip",
            )
        )
    return _layout(
        fig, height, "KL: information in the code (nats)", "MSE: reconstruction error", dark=dark
    )
