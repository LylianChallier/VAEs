"""Train the grid of pretrained models offline and write the artefacts the app reads.

    uv run --group train python scripts/train_pretrained.py --config configs/pretrained.yaml
    uv run --group train python scripts/train_pretrained.py --config configs/pretrained.yaml --smoke

Options: --only <glob> (repeatable) trains a subset, --skip-existing resumes an interrupted run,
--device forces a device, --out changes the output folder. The manifest is rebuilt after each
model, so an interrupted run still leaves a valid folder.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vae_explorer.data import get_info, load_split, to_uint8  # noqa: E402
from vae_explorer.models import build_model, model_kwargs  # noqa: E402
from vae_explorer.pretrained import build_manifest, save_weights  # noqa: E402
from vae_explorer.train import TrainConfig, pick_device, train  # noqa: E402
from vae_explorer.viz import grid_image  # noqa: E402

MAX_STEP_POINTS = 1000


def model_name(dataset: str, kind: str, beta: float, latent_dim: int) -> str:
    beta_part = f"-b{beta:g}" if kind == "betavae" or (kind == "sigmavae" and beta != 1) else ""
    return f"{dataset}-{kind}{beta_part}-z{latent_dim}"


def expand_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    runs = []
    for dataset, ds_cfg in cfg["datasets"].items():
        get_info(dataset)  # fail early on a typo
        for latent_dim in ds_cfg["latent_dims"]:
            for spec in cfg["models"]:
                kind = spec["kind"]
                if kind == "betavae" and "beta" not in spec:
                    raise ValueError(f"betavae needs a beta: {spec}")
                beta = 1.0 if kind == "vae" else float(spec.get("beta", 1.0))
                runs.append(
                    {
                        "name": model_name(dataset, kind, beta, latent_dim),
                        "dataset": dataset,
                        "kind": kind,
                        "beta": beta,
                        "latent_dim": int(latent_dim),
                        "hidden_dims": list(ds_cfg["hidden_dims"]),
                        "max_epochs": int(ds_cfg["max_epochs"]),
                    }
                )
    names = [r["name"] for r in runs]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate model names in the grid: {names}")
    return runs


def fixed_indices(n: int, k: int, seed: int) -> torch.Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))[: min(k, n)]


@torch.no_grad()
def encode_means(model: torch.nn.Module, x: torch.Tensor, batch: int = 1000) -> torch.Tensor:
    return torch.cat([model.encode(x[i : i + batch])[0] for i in range(0, len(x), batch)])


def pca_2d(z: torch.Tensor) -> dict[str, np.ndarray]:
    mean = z.mean(0)
    _, s, vh = torch.linalg.svd(z - mean, full_matrices=False)
    components = vh[:2]
    variance = s.pow(2)
    return {
        "pca": ((z - mean) @ components.T).numpy().astype(np.float32),
        "pca_components": components.numpy().astype(np.float32),
        "pca_mean": mean.numpy().astype(np.float32),
        "pca_explained": (variance[:2] / variance.sum()).numpy().astype(np.float32),
    }


@torch.no_grad()
def fp16_max_diff(model: torch.nn.Module, z: torch.Tensor) -> float:
    half = copy.deepcopy(model)
    for t in list(half.parameters()) + list(half.buffers()):
        if t.is_floating_point():
            t.data = t.data.half().float()
    return (model.decode(z) - half.decode(z)).abs().max().item()


def write_dataset_images(
    out: Path, dataset: str, test_x: torch.Tensor, test_y: torch.Tensor, n: int, seed: int
) -> torch.Tensor:
    idx = fixed_indices(len(test_x), n, seed)
    path = out / "datasets" / f"{dataset}_test.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        images=to_uint8(test_x[idx]),
        labels=test_y[idx].numpy().astype(np.int64),
        index=idx.numpy().astype(np.int64),
    )
    return idx


def train_one(
    run: dict[str, Any],
    cfg: dict[str, Any],
    data: dict[str, tuple[torch.Tensor, ...]],
    out: Path,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    seed = int(cfg["seed"])
    art = cfg["artefacts"]
    train_x, test_x, test_y, fixed_idx = data[run["dataset"]]
    info = get_info(run["dataset"])

    torch.manual_seed(seed)
    model = build_model(
        run["kind"], info.shape, run["latent_dim"], run["hidden_dims"], beta=run["beta"]
    )
    tcfg = TrainConfig(
        epochs=run["max_epochs"],
        batch_size=int(cfg["training"]["batch_size"]),
        lr=float(cfg["training"]["lr"]),
        patience=cfg["training"].get("patience"),
        min_delta=float(cfg["training"].get("min_delta", 0.0)),
        callback_every=0,
        seed=seed,
    )
    bar = tqdm(total=run["max_epochs"], desc=run["name"], unit="epoch", leave=False)

    def on_epoch(progress) -> None:
        h = progress.history
        bar.n = len(h["epoch"])
        bar.set_postfix(test_loss=f"{h['test_loss'][-1]:.2f}", mse=f"{h['test_mse'][-1]:.4f}")
        bar.refresh()

    result = train(model, train_x, test_x, tcfg, device=device, callback=on_epoch)
    bar.close()

    model = result.model.cpu().eval()
    folder = out / run["name"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").unlink(missing_ok=True)  # marks the folder incomplete until the end

    # Weights: fp16 when the decoder output is unchanged within the tolerance.
    z_check = torch.randn(256, run["latent_dim"], generator=torch.Generator().manual_seed(seed))
    diff = fp16_max_diff(model, z_check)
    use_fp16 = diff <= float(art["fp16_tolerance"])
    save_weights(
        model, folder / "weights.safetensors", torch.float16 if use_fp16 else torch.float32
    )

    metrics = {f"test_{k}": round(v, 6) for k, v in result.best_metrics.items()}
    metrics.update(
        best_epoch=result.best_epoch,
        epochs_run=result.epochs_run,
        stop_reason=result.stop_reason,
        steps=result.steps,
        train_time_s=result.train_time_s,
        device=result.device,
        n_params=sum(p.numel() for p in model.parameters()),
        weights_dtype="float16" if use_fp16 else "float32",
        fp16_max_abs_diff=round(diff, 6),
    )
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))

    every = max(1, len(result.step_losses) // MAX_STEP_POINTS)
    losses = dict(result.history)
    losses["step_losses"] = [[s, round(v, 4)] for s, v in result.step_losses[::every]]
    (folder / "losses.json").write_text(json.dumps(losses))

    # Latent means of the test set (all points in 2-D, a PCA of a subset otherwise).
    if run["latent_dim"] == 2:
        idx = torch.arange(len(test_x))
    else:
        idx = fixed_indices(len(test_x), int(art["pca_points"]), seed)
    mu = encode_means(model, test_x[idx])
    latents = {
        "mu": mu.numpy().astype(np.float32),
        "labels": test_y[idx].numpy().astype(np.int64),
        "index": idx.numpy().astype(np.int64),
    }
    if run["latent_dim"] > 2:
        latents.update(pca_2d(mu))
    np.savez_compressed(folder / "latents.npz", **latents)

    # Fixed reconstructions (decoded from the posterior mean) and fixed prior samples.
    n_rec = int(art["n_reconstructions"])
    originals = test_x[fixed_idx[:n_rec]]
    with torch.no_grad():
        recon = model.decode(model.encode(originals)[0])
        z = torch.randn(
            int(art["n_samples"]),
            run["latent_dim"],
            generator=torch.Generator().manual_seed(seed + 1),
        )
        samples = model.decode(z)
    grid_image(torch.cat([originals, recon]), nrow=n_rec).save(folder / "reconstructions.png")
    grid_image(samples, nrow=int(np.sqrt(len(samples)))).save(folder / "samples.png")

    config = {
        "name": run["name"],
        "dataset": run["dataset"],
        "kind": run["kind"],
        "model": model_kwargs(model),
        "training": asdict(tcfg) | {"max_epochs": run["max_epochs"]},
        "data": {
            "scaling": "x / 127.5 - 1 (pixels in [-1, 1])",
            "train_images": len(train_x),
            "test_images": len(test_x),
        },
        "smoke": smoke,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "platform": platform.platform(),
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pretrained.yaml"))
    parser.add_argument(
        "--out", type=Path, help="output folder (default: output_dir in the config)"
    )
    parser.add_argument("--only", action="append", default=[], help="glob on model names")
    parser.add_argument("--skip-existing", action="store_true", help="skip completed models")
    parser.add_argument("--device", default=None, help="auto, mps, cuda or cpu")
    parser.add_argument("--smoke", action="store_true", help="one tiny config, < 1 min")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    train_subset = test_subset = None
    if args.smoke:
        cfg = cfg | {"datasets": cfg["smoke"]["datasets"], "models": cfg["smoke"]["models"]}
        train_subset, test_subset = cfg["smoke"]["train_subset"], cfg["smoke"]["test_subset"]
    out = args.out or Path(cfg["output_dir"])
    device = pick_device(args.device or cfg.get("device", "auto"))
    seed = int(cfg["seed"])

    runs = expand_grid(cfg)
    if args.only:
        runs = [r for r in runs if any(fnmatch.fnmatch(r["name"], p) for p in args.only)]
    if args.skip_existing:
        runs = [r for r in runs if not (out / r["name"] / "config.json").is_file()]
    for r in runs:
        done = out / r["name"] / "config.json"
        if args.smoke and done.is_file() and not json.loads(done.read_text()).get("smoke"):
            print(f"Refusing to overwrite the full model {r['name']} with a smoke run: use --out.")
            return 1
    if not runs:
        print("Nothing to train.")
        return 0

    print(f"{len(runs)} model(s) on {device} → {out}")
    out.mkdir(parents=True, exist_ok=True)
    data: dict[str, tuple[torch.Tensor, ...]] = {}
    t0 = time.perf_counter()
    for run in tqdm(runs, desc="grid", unit="model"):
        ds = run["dataset"]
        if ds not in data:
            train_x, _ = load_split(ds, train=True, subset=train_subset, seed=seed)
            test_x, test_y = load_split(ds, train=False, subset=test_subset, seed=seed)
            fixed_idx = write_dataset_images(
                out, ds, test_x, test_y, int(cfg["artefacts"]["n_test_images"]), seed
            )
            data[ds] = (train_x, test_x, test_y, fixed_idx)
        metrics = train_one(run, cfg, data, out, device, args.smoke)
        tqdm.write(
            f"{run['name']}: test loss {metrics['test_loss']:.2f}, "
            f"MSE {metrics['test_mse']:.4f}, KL {metrics['test_kl_loss']:.2f}, "
            f"{metrics['epochs_run']} epochs ({metrics['stop_reason']}), "
            f"{metrics['train_time_s']:.0f} s, {metrics['weights_dtype']}"
        )
        manifest = build_manifest(out)
        manifest["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min. Manifest: {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
