"""Pretrained models: manifest, download from the Hugging Face Hub, cached loading.

Layout of the artefact folder (local, or the HF model repo):

    manifest.json                       name → config, metrics, files with SHA-256
    datasets/<dataset>_test.npz         fixed test images (uint8) and labels used by the app
    <name>/weights.safetensors          state dict (fp16 when the decoder output is unchanged)
    <name>/config.json, metrics.json, losses.json
    <name>/latents.npz                  test-set latent means (+ 2-D PCA when latent_dim > 2)
    <name>/reconstructions.png, samples.png

Source selection (environment variables):
    VAE_PRETRAINED_LOCAL     read from this folder instead of the Hub (no network)
    VAE_PRETRAINED_REPO      HF model repo (default LylianChallier/vae-explorer-pretrained)
    VAE_PRETRAINED_REVISION  branch, tag or commit (default main)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

# The Hub client reads its download timeout at import time; 10 s is short for a cold start.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from vae_explorer.data import get_info  # noqa: E402
from vae_explorer.models import MODEL_KINDS, build_model  # noqa: E402

DEFAULT_REPO = "LylianChallier/vae-explorer-pretrained"
SCHEMA_VERSION = 1
ETAG_TIMEOUT_S = 10
MODEL_FILES = {
    "weights": "weights.safetensors",
    "metrics": "metrics.json",
    "losses": "losses.json",
    "latents": "latents.npz",
    "reconstructions": "reconstructions.png",
    "samples": "samples.png",
    "config": "config.json",  # written last: a folder with config.json is complete
}
METRIC_KEYS = (
    "test_loss",
    "test_recon_loss",
    "test_kl_loss",
    "test_mse",
    "best_epoch",
    "epochs_run",
    "train_time_s",
    "device",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """The manifest does not follow the expected schema."""


class PretrainedUnavailable(RuntimeError):
    """A pretrained file could not be fetched or does not match its checksum."""


# ---------------------------------------------------------------------------- source


def local_root() -> Path | None:
    value = os.environ.get("VAE_PRETRAINED_LOCAL")
    return Path(value) if value else None


def repo_id() -> str:
    return os.environ.get("VAE_PRETRAINED_REPO", DEFAULT_REPO)


def source_label() -> str:
    root = local_root()
    return f"local folder {root}" if root else f"Hugging Face Hub {repo_id()}"


def fetch(relpath: str) -> Path:
    """Local path of an artefact file, downloading it from the Hub if needed (cached on disk)."""
    root = local_root()
    if root is not None:
        path = root / relpath
        if not path.is_file():
            raise PretrainedUnavailable(f"{path} not found (VAE_PRETRAINED_LOCAL={root})")
        return path
    try:
        return Path(
            hf_hub_download(
                repo_id(),
                relpath,
                revision=os.environ.get("VAE_PRETRAINED_REVISION"),
                etag_timeout=ETAG_TIMEOUT_S,
            )
        )
    except (HfHubHTTPError, EntryNotFoundError, OSError, ValueError) as exc:
        raise PretrainedUnavailable(
            f"Could not download {relpath} from {repo_id()}: {exc}"
        ) from exc


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_checked(entry: dict[str, Any]) -> Path:
    path = fetch(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise PretrainedUnavailable(f"Checksum mismatch for {entry['path']}")
    return path


# ---------------------------------------------------------------------------- manifest


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ManifestError(message)


def _check_file_entry(entry: Any, where: str) -> None:
    _require(isinstance(entry, dict), f"{where}: expected an object")
    _require(isinstance(entry.get("path"), str) and entry["path"], f"{where}: missing path")
    _require(
        isinstance(entry.get("sha256"), str) and bool(_SHA256.match(entry["sha256"])),
        f"{where}: sha256 must be 64 hex characters",
    )


def validate_manifest(manifest: Any) -> dict[str, Any]:
    """Check the manifest schema and return it unchanged; raise `ManifestError` otherwise."""
    _require(isinstance(manifest, dict), "manifest: expected an object")
    _require(
        manifest.get("schema_version") == SCHEMA_VERSION,
        f"manifest: schema_version must be {SCHEMA_VERSION}",
    )
    datasets = manifest.get("datasets")
    models = manifest.get("models")
    _require(
        isinstance(datasets, dict) and datasets, "manifest: datasets must be a non-empty object"
    )
    _require(isinstance(models, dict) and models, "manifest: models must be a non-empty object")

    for name, ds in datasets.items():
        where = f"datasets.{name}"
        _require(isinstance(ds, dict), f"{where}: expected an object")
        shape = ds.get("shape")
        _require(
            isinstance(shape, list) and len(shape) == 3 and all(isinstance(v, int) for v in shape),
            f"{where}: shape must be [C, H, W]",
        )
        _require(isinstance(ds.get("classes"), list) and ds["classes"], f"{where}: missing classes")
        _check_file_entry(ds.get("test_images"), f"{where}.test_images")

    for name, model in models.items():
        where = f"models.{name}"
        _require(isinstance(model, dict), f"{where}: expected an object")
        _require(
            model.get("dataset") in datasets, f"{where}: unknown dataset {model.get('dataset')!r}"
        )
        _require(model.get("kind") in MODEL_KINDS, f"{where}: kind must be one of {MODEL_KINDS}")
        latent = model.get("latent_dim")
        _require(isinstance(latent, int) and latent > 0, f"{where}: latent_dim must be > 0")
        _require(isinstance(model.get("beta"), (int, float)), f"{where}: beta must be a number")
        config = model.get("config")
        _require(isinstance(config, dict), f"{where}: missing config")
        _require(isinstance(config.get("model"), dict), f"{where}.config: missing model kwargs")
        _require(config.get("kind") == model["kind"], f"{where}.config: kind does not match")
        metrics = model.get("metrics")
        _require(isinstance(metrics, dict), f"{where}: missing metrics")
        missing = [k for k in METRIC_KEYS if k not in metrics]
        _require(not missing, f"{where}.metrics: missing {missing}")
        files = model.get("files")
        _require(isinstance(files, dict), f"{where}: missing files")
        for key in MODEL_FILES:
            _check_file_entry(files.get(key), f"{where}.files.{key}")
    return manifest


def file_entry(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def build_manifest(root: Path) -> dict[str, Any]:
    """Scan an artefact folder written by scripts/train_pretrained.py and build its manifest."""
    datasets: dict[str, Any] = {}
    for npz in sorted((root / "datasets").glob("*_test.npz")):
        name = npz.name.removesuffix("_test.npz")
        info = get_info(name)
        datasets[name] = {
            "title": info.title,
            "shape": list(info.shape),
            "classes": list(info.classes),
            "test_images": file_entry(root, npz),
        }
    models: dict[str, Any] = {}
    for config_path in sorted(root.glob("*/config.json")):
        folder = config_path.parent
        missing = [f for f in MODEL_FILES.values() if not (folder / f).is_file()]
        if missing:
            raise ManifestError(f"{folder}: missing {missing}")
        config = json.loads(config_path.read_text())
        models[folder.name] = {
            "dataset": config["dataset"],
            "kind": config["kind"],
            "beta": config["model"]["beta"],
            "latent_dim": config["model"]["latent_dim"],
            "config": config,
            "metrics": json.loads((folder / MODEL_FILES["metrics"]).read_text()),
            "files": {key: file_entry(root, folder / f) for key, f in MODEL_FILES.items()},
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "datasets": datasets,
        "models": models,
    }
    return validate_manifest(manifest)


def load_manifest() -> dict[str, Any]:
    path = fetch("manifest.json")
    try:
        manifest = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest.json is not valid JSON: {exc}") from exc
    return validate_manifest(manifest)


# ---------------------------------------------------------------------------- weights


def save_weights(model: nn.Module, path: Path, dtype: torch.dtype = torch.float32) -> None:
    """Save the state dict as safetensors, casting floating tensors to `dtype`."""
    state = {
        k: (v.detach().to("cpu", dtype) if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))


def model_from_config(config: dict[str, Any]) -> nn.Module:
    m = config["model"]
    return build_model(
        config["kind"],
        (m["input_channels"], m["input_height"], m["input_width"]),
        latent_dim=m["latent_dim"],
        hidden_dims=m["hidden_dims"],
        beta=m["beta"],
        recon_loss_type=m["recon_loss_type"],
    )


def load_weights(model: nn.Module, path: Path) -> nn.Module:
    state = load_file(str(path))
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_model(manifest: dict[str, Any], name: str) -> nn.Module:
    """Build the model of `name` and load its weights (float32, eval mode, CPU)."""
    try:
        entry = manifest["models"][name]
    except KeyError:
        raise PretrainedUnavailable(f"No pretrained model named {name!r}") from None
    model = model_from_config(entry["config"])
    return load_weights(model, fetch_checked(entry["files"]["weights"]))


def load_latents(manifest: dict[str, Any], name: str) -> dict[str, np.ndarray]:
    path = fetch_checked(manifest["models"][name]["files"]["latents"])
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def load_test_images(manifest: dict[str, Any], dataset: str) -> dict[str, np.ndarray]:
    """Fixed test images of a dataset: {'images': uint8 [N, H, W, C], 'labels': [N]}."""
    path = fetch_checked(manifest["datasets"][dataset]["test_images"])
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def load_json(manifest: dict[str, Any], name: str, key: str) -> dict[str, Any]:
    return json.loads(fetch_checked(manifest["models"][name]["files"][key]).read_text())


def file_path(manifest: dict[str, Any], name: str, key: str) -> Path:
    return fetch_checked(manifest["models"][name]["files"][key])


# ---------------------------------------------------------------------------- Streamlit caches


@st.cache_resource(show_spinner=False)
def cached_manifest() -> dict[str, Any]:
    return load_manifest()


@st.cache_resource(show_spinner=False, max_entries=32)
def cached_model(name: str) -> nn.Module:
    return load_model(cached_manifest(), name)


@st.cache_resource(show_spinner=False, max_entries=32)
def cached_latents(name: str) -> dict[str, np.ndarray]:
    return load_latents(cached_manifest(), name)


@st.cache_resource(show_spinner=False)
def cached_test_images(dataset: str) -> dict[str, np.ndarray]:
    return load_test_images(cached_manifest(), dataset)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_json(name: str, key: str) -> dict[str, Any]:
    return load_json(cached_manifest(), name, key)
