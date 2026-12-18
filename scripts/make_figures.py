"""Build the README figures (img/results/) and results/metrics.md from the pretrained artefacts.

    uv run --group train python scripts/make_figures.py                       # artifacts/pretrained
    uv run --group train python scripts/make_figures.py --artifacts <folder>
    uv run --group train python scripts/make_figures.py --hub                 # the HF repo

Never edit results/metrics.md by hand: it is generated from manifest.json.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vae_explorer import pretrained as pt  # noqa: E402
from vae_explorer.data import DATASETS, get_info, to_float  # noqa: E402
from vae_explorer.models import MODEL_KINDS  # noqa: E402
from vae_explorer.viz import GRID, INK, INK_2, MUTED, SERIES, grid_image  # noqa: E402

KIND_LABEL = {"vae": "VAE", "betavae": "β-VAE", "sigmavae": "σ-VAE"}
HIGHLIGHT = {"mnist": [0, 1, 7], "fashion-mnist": [1, 5, 8], "cifar10": [0, 1, 6]}
N_IMAGES = 8

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": MUTED,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def label(entry: dict[str, Any]) -> str:
    kind = KIND_LABEL[entry["kind"]]
    return f"{kind} β={entry['beta']:g}" if entry["kind"] == "betavae" else kind


def ordered(models: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return sorted(
        models.items(),
        key=lambda kv: (
            list(DATASETS).index(kv[1]["dataset"]),
            kv[1]["latent_dim"],
            MODEL_KINDS.index(kv[1]["kind"]),
            kv[1]["beta"],
        ),
    )


def peers(manifest: dict[str, Any], dataset: str, latent: int) -> list[tuple[str, dict[str, Any]]]:
    return [
        (n, m)
        for n, m in ordered(manifest["models"])
        if m["dataset"] == dataset and m["latent_dim"] == latent
    ]


def labelled_rows(rows: list[tuple[str, torch.Tensor]], path: Path) -> None:
    """One image strip per row, with the row name on the left."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.05 * len(rows)))
    axes = np.atleast_1d(axes)
    for ax, (name, images) in zip(axes, rows, strict=True):
        ax.imshow(grid_image(images, nrow=len(images), scale=1, padding=2), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


@torch.inference_mode()
def reconstructions_and_samples(
    manifest: dict[str, Any], dataset: str, latent: int, out: Path
) -> list[Path]:
    group = peers(manifest, dataset, latent)
    if not group:
        return []
    test = pt.load_test_images(manifest, dataset)
    x = to_float(test["images"][:N_IMAGES])
    rec_rows: list[tuple[str, torch.Tensor]] = [("input", x)]
    sample_rows: list[tuple[str, torch.Tensor]] = []
    z = torch.randn(N_IMAGES, latent, generator=torch.Generator().manual_seed(0))
    for name, entry in group:
        model = pt.load_model(manifest, name)
        rec_rows.append((label(entry), model.decode(model.encode(x)[0])))
        sample_rows.append((label(entry), model.decode(z)))
    paths = [
        out / f"{dataset}_z{latent}_reconstructions.png",
        out / f"{dataset}_z{latent}_samples.png",
    ]
    labelled_rows(rec_rows, paths[0])
    labelled_rows(sample_rows, paths[1])
    return paths


def tradeoff(manifest: dict[str, Any], out: Path) -> Path | None:
    """Test MSE against test KL for each β, one panel per dataset (latent dim 16)."""
    datasets = [d for d in DATASETS if peers(manifest, d, 16)]
    if not datasets:
        return None
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.6), squeeze=False)
    for ax, dataset in zip(axes[0], datasets, strict=True):
        group = peers(manifest, dataset, 16)
        beta_family = sorted(
            [m for _, m in group if m["kind"] in ("vae", "betavae")], key=lambda m: m["beta"]
        )
        kl = [m["metrics"]["test_kl_loss"] for m in beta_family]
        mse = [m["metrics"]["test_mse"] for m in beta_family]
        ax.plot(kl, mse, "-o", color=SERIES[0], lw=2, ms=6, label="VAE / β-VAE")
        for m, xk, ym in zip(beta_family, kl, mse, strict=True):
            ax.annotate(
                f"β={m['beta']:g}", (xk, ym), textcoords="offset points", xytext=(6, 4), color=INK_2
            )
        sigma = [m for _, m in group if m["kind"] == "sigmavae"]
        if sigma:
            ax.plot(
                [m["metrics"]["test_kl_loss"] for m in sigma],
                [m["metrics"]["test_mse"] for m in sigma],
                "D",
                color=SERIES[1],
                ms=7,
                label="σ-VAE",
            )
        ax.set_title(get_info(dataset).title, color=INK, fontsize=11)
        ax.set_xlabel("test KL (nats per image)")
        ax.set_ylabel("test MSE (pixels in [0, 1])")
    axes[0][0].legend(frameon=False, loc="upper right")
    fig.suptitle("Reconstruction against KL as β grows (latent dim 16)", color=INK, fontsize=12)
    fig.tight_layout()
    path = out / "beta_tradeoff.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def latent_maps(manifest: dict[str, Any], dataset: str, out: Path) -> Path | None:
    group = peers(manifest, dataset, 2)
    if not group:
        return None
    info = get_info(dataset)
    highlight = HIGHLIGHT[dataset]
    fig, axes = plt.subplots(1, len(group), figsize=(3.2 * len(group), 3.4), squeeze=False)
    for ax, (name, entry) in zip(axes[0], group, strict=True):
        lat = pt.load_latents(manifest, name)
        mu, labels = lat["mu"], lat["labels"]
        rest = ~np.isin(labels, highlight)
        ax.scatter(mu[rest, 0], mu[rest, 1], s=2, color=MUTED, alpha=0.5, lw=0, label="other")
        for slot, cls in enumerate(highlight):
            mask = labels == cls
            ax.scatter(
                mu[mask, 0], mu[mask, 1], s=3, color=SERIES[slot], lw=0, label=info.classes[cls]
            )
        ax.set_title(label(entry), color=INK, fontsize=11)
        ax.set_xlabel("z₁")
        ax.set_ylabel("z₂")
    axes[0][-1].legend(frameon=False, markerscale=4, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.suptitle(
        f"{info.title}: posterior means of the test set (latent dim 2)", color=INK, fontsize=12
    )
    fig.tight_layout()
    path = out / f"{dataset}_z2_latent_maps.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def metrics_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        "# Pretrained models: test metrics",
        "",
        "<!-- Generated by scripts/make_figures.py from manifest.json. Do not edit by hand. -->",
        "",
        "Test MSE is per pixel with pixels in [0, 1]. KL is in nats per image. Test loss is each",
        "model's own objective (summed squared error + β·KL for VAE and β-VAE, Gaussian negative",
        "log-likelihood + KL for σ-VAE), so it is not comparable across model kinds.",
        "Epochs: best epoch / epochs run (early stopping on the test loss).",
        "",
        "| dataset | model | β | latent dim | test MSE | test KL | test loss | epochs "
        "| train time | device |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, m in ordered(manifest["models"]):
        x = m["metrics"]
        lines.append(
            f"| {get_info(m['dataset']).title} | {KIND_LABEL[m['kind']]} | {m['beta']:g} "
            f"| {m['latent_dim']} | {x['test_mse']:.4f} | {x['test_kl_loss']:.2f} "
            f"| {x['test_loss']:.2f} | {x['best_epoch']}/{x['epochs_run']} "
            f"| {x['train_time_s'] / 60:.1f} min | {x['device']} |"
        )
    created = manifest.get("created")
    if created:
        lines += ["", f"Manifest created {created}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/pretrained"))
    parser.add_argument("--hub", action="store_true", help="read from the HF repo instead")
    parser.add_argument("--img-dir", type=Path, default=Path("img/results"))
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.md"))
    args = parser.parse_args()

    if not args.hub:
        os.environ["VAE_PRETRAINED_LOCAL"] = str(args.artifacts)
    try:
        manifest = pt.load_manifest()
    except (pt.PretrainedUnavailable, pt.ManifestError) as exc:
        print(f"Cannot read the artefacts: {exc}")
        return 1
    smoke = [n for n, m in manifest["models"].items() if m["config"].get("smoke")]
    if smoke:
        print(f"Warning: smoke-test models in the artefacts: {smoke}")

    args.img_dir.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for dataset in DATASETS:
        for latent in sorted({m["latent_dim"] for m in manifest["models"].values()}):
            written += reconstructions_and_samples(manifest, dataset, latent, args.img_dir)
        path = latent_maps(manifest, dataset, args.img_dir)
        written += [path] if path else []
    path = tradeoff(manifest, args.img_dir)
    written += [path] if path else []
    args.metrics.write_text(metrics_markdown(manifest))
    written.append(args.metrics)
    for p in written:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
