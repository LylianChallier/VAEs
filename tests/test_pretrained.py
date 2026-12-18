"""Manifest schema and loading of pretrained models through the Hub code path (mocked)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vae_explorer import pretrained
from vae_explorer.models import build_model, model_kwargs
from vae_explorer.pretrained import (
    ManifestError,
    PretrainedUnavailable,
    build_manifest,
    save_weights,
    validate_manifest,
)

NAME = "mnist-betavae-b4-z2"


def _write_artefacts(root: Path, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    torch.manual_seed(0)
    model = build_model("betavae", (1, 28, 28), latent_dim=2, hidden_dims=[8, 16], beta=4.0)
    model.eval()
    (root / "datasets").mkdir(parents=True)
    images = np.random.default_rng(0).integers(0, 256, (8, 28, 28, 1), dtype=np.uint8)
    np.savez(root / "datasets" / "mnist_test.npz", images=images, labels=np.arange(8))
    folder = root / NAME
    folder.mkdir()
    save_weights(model, folder / "weights.safetensors", dtype)
    metrics = {
        "test_loss": 1.0,
        "test_recon_loss": 0.5,
        "test_kl_loss": 0.1,
        "test_mse": 0.01,
        "best_epoch": 1,
        "epochs_run": 1,
        "train_time_s": 0.1,
        "device": "cpu",
    }
    (folder / "metrics.json").write_text(json.dumps(metrics))
    (folder / "losses.json").write_text(json.dumps({"epoch": [1], "test_loss": [1.0]}))
    np.savez(folder / "latents.npz", mu=np.zeros((8, 2), np.float32), labels=np.arange(8))
    (folder / "reconstructions.png").write_bytes(b"png")
    (folder / "samples.png").write_bytes(b"png")
    config = {"dataset": "mnist", "kind": "betavae", "model": model_kwargs(model)}
    (folder / "config.json").write_text(json.dumps(config))
    (root / "manifest.json").write_text(json.dumps(build_manifest(root)))
    return model


@pytest.fixture
def artefacts(tmp_path: Path) -> tuple[Path, torch.nn.Module]:
    root = tmp_path / "pretrained"
    return root, _write_artefacts(root)


@pytest.fixture
def hub(artefacts, monkeypatch):
    """Serve the temp folder through a mocked `hf_hub_download`, as the app does on the Hub."""
    root, model = artefacts
    calls = []

    def fake_download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = root / filename
        if not path.exists():
            raise pretrained.EntryNotFoundError(f"{filename} not found")
        return str(path)

    monkeypatch.delenv("VAE_PRETRAINED_LOCAL", raising=False)
    monkeypatch.setenv("VAE_PRETRAINED_REPO", "someone/some-repo")
    monkeypatch.setattr(pretrained, "hf_hub_download", fake_download)
    return root, model, calls


def _decode(model: torch.nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return model.decode(torch.linspace(-2, 2, 10).view(5, 2))


def test_load_model_through_hub_code_path(hub) -> None:
    _, model, calls = hub
    manifest = pretrained.load_manifest()
    loaded = pretrained.load_model(manifest, NAME)
    assert not loaded.training
    torch.testing.assert_close(_decode(loaded), _decode(model))
    fetched = [f for _, f in calls]
    assert fetched == ["manifest.json", f"{NAME}/weights.safetensors"]
    assert {r for r, _ in calls} == {"someone/some-repo"}
    images = pretrained.load_test_images(manifest, "mnist")
    assert images["images"].shape == (8, 28, 28, 1)


def test_local_folder(artefacts, monkeypatch) -> None:
    root, model = artefacts
    monkeypatch.setenv("VAE_PRETRAINED_LOCAL", str(root))
    manifest = pretrained.load_manifest()
    torch.testing.assert_close(_decode(pretrained.load_model(manifest, NAME)), _decode(model))
    assert pretrained.load_latents(manifest, NAME)["mu"].shape == (8, 2)


def test_fp16_weights_load_as_float32(tmp_path, monkeypatch) -> None:
    root = tmp_path / "fp16"
    model = _write_artefacts(root, dtype=torch.float16)
    monkeypatch.setenv("VAE_PRETRAINED_LOCAL", str(root))
    loaded = pretrained.load_model(pretrained.load_manifest(), NAME)
    assert all(p.dtype == torch.float32 for p in loaded.parameters())
    torch.testing.assert_close(_decode(loaded), _decode(model), atol=1e-2, rtol=0)


def test_checksum_mismatch(artefacts, monkeypatch) -> None:
    root, _ = artefacts
    monkeypatch.setenv("VAE_PRETRAINED_LOCAL", str(root))
    manifest = pretrained.load_manifest()
    (root / NAME / "weights.safetensors").write_bytes(b"corrupted")
    with pytest.raises(PretrainedUnavailable, match="Checksum"):
        pretrained.load_model(manifest, NAME)


def test_missing_file_on_hub(hub) -> None:
    root, _, _ = hub
    (root / "manifest.json").unlink()
    with pytest.raises(PretrainedUnavailable):
        pretrained.load_manifest()


def test_valid_manifest(artefacts) -> None:
    root, _ = artefacts
    manifest = json.loads((root / "manifest.json").read_text())
    assert validate_manifest(manifest) is manifest
    entry = manifest["models"][NAME]
    assert (entry["kind"], entry["beta"], entry["latent_dim"]) == ("betavae", 4.0, 2)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(schema_version=99),
        lambda m: m.update(models={}),
        lambda m: m["models"][NAME].update(dataset="svhn"),
        lambda m: m["models"][NAME].update(kind="gan"),
        lambda m: m["models"][NAME].update(latent_dim=0),
        lambda m: m["models"][NAME]["metrics"].pop("test_loss"),
        lambda m: m["models"][NAME]["files"].pop("weights"),
        lambda m: m["models"][NAME]["files"]["samples"].update(sha256="xyz"),
        lambda m: m["datasets"]["mnist"].update(shape=[28, 28]),
    ],
)
def test_invalid_manifests(artefacts, mutate) -> None:
    root, _ = artefacts
    manifest = copy.deepcopy(json.loads((root / "manifest.json").read_text()))
    mutate(manifest)
    with pytest.raises(ManifestError):
        validate_manifest(manifest)


def test_incomplete_model_folder(artefacts) -> None:
    root, _ = artefacts
    (root / NAME / "samples.png").unlink()
    with pytest.raises(ManifestError, match="missing"):
        build_manifest(root)
