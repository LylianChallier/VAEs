"""Upload artifacts/pretrained/ to the Hugging Face model repo, with a generated model card.

Owner only. Needs a write token in the environment:

    HF_TOKEN=hf_... uv run python scripts/upload_pretrained.py
    uv run python scripts/upload_pretrained.py --dry-run     # write README.md only, no upload

The repo defaults to VAE_PRETRAINED_REPO or LylianChallier/vae-explorer-pretrained.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vae_explorer.data import get_info  # noqa: E402
from vae_explorer.models import MODEL_KINDS  # noqa: E402
from vae_explorer.pretrained import (  # noqa: E402
    DEFAULT_REPO,
    ManifestError,
    sha256,
    validate_manifest,
)

KIND_LABEL = {"vae": "VAE", "betavae": "β-VAE", "sigmavae": "σ-VAE"}
APP_URL = "https://lylianchallier-vae.streamlit.app/"
CODE_URL = "https://github.com/LylianChallier/VAEs"


def check_files(root: Path, manifest: dict[str, Any]) -> None:
    entries = [d["test_images"] for d in manifest["datasets"].values()]
    entries += [f for m in manifest["models"].values() for f in m["files"].values()]
    for entry in entries:
        path = root / entry["path"]
        if not path.is_file():
            raise ManifestError(f"{path} is listed in the manifest but missing")
        if sha256(path) != entry["sha256"]:
            raise ManifestError(f"{path} does not match its SHA-256 in the manifest")


def model_card(manifest: dict[str, Any]) -> str:
    rows = []
    models = sorted(
        manifest["models"].items(),
        key=lambda kv: (
            kv[1]["dataset"],
            kv[1]["latent_dim"],
            MODEL_KINDS.index(kv[1]["kind"]),
            kv[1]["beta"],
        ),
    )
    for name, m in models:
        x = m["metrics"]
        rows.append(
            f"| `{name}` | {get_info(m['dataset']).title} | {KIND_LABEL[m['kind']]} "
            f"| {m['beta']:g} | {m['latent_dim']} | {x['test_mse']:.4f} | {x['test_kl_loss']:.2f} "
            f"| {x['test_loss']:.2f} | {x['best_epoch']}/{x['epochs_run']} |"
        )
    table = "\n".join(rows)
    return f"""---
license: mit
library_name: pytorch
tags:
  - vae
  - beta-vae
  - generative-models
datasets:
  - ylecun/mnist
  - zalando-datasets/fashion_mnist
  - uoft-cs/cifar10
---

# VAE Explorer: pretrained VAE, β-VAE and σ-VAE

Small convolutional VAEs used by the [VAE Explorer app]({APP_URL}). Code, training script and
model definitions: [{CODE_URL}]({CODE_URL}).

- **VAE**: Kingma & Welling (2014), summed squared error + KL.
- **β-VAE**: Higgins et al. (2017), summed squared error + β·KL.
- **σ-VAE**: Rybkin et al. (2021), Gaussian negative log-likelihood with an analytic variance + KL.

Pixels are scaled to [-1, 1]; the decoder ends with tanh. Each model was trained with Adam
(lr 1e-3) and early stopping on the test loss; the weights of the best epoch are kept.

## Files

- `manifest.json`: every model with its config, metrics and file checksums.
- `<name>/weights.safetensors`: state dict (fp16 when the decoder output moves less than 1e-3).
- `<name>/config.json`, `metrics.json`, `losses.json`: settings, test metrics, curves.
- `<name>/latents.npz`: posterior means of test images (and a 2-D PCA when latent dim > 2).
- `<name>/reconstructions.png`, `samples.png`: fixed reconstructions and prior samples.
- `datasets/<dataset>_test.npz`: the fixed test images used by the app.

## Models

Test MSE is per pixel with pixels in [0, 1]. KL is in nats per image. Test loss is each model's
own objective, so it is not comparable across model kinds. Epochs: best / run.

| name | dataset | model | β | latent dim | test MSE | test KL | test loss | epochs |
|---|---|---|---|---|---|---|---|---|
{table}

## Load a model

```python
from vae_explorer import pretrained as pt   # from {CODE_URL}

manifest = pt.load_manifest()
model = pt.load_model(manifest, "mnist-betavae-b4-z16")
```

## License

MIT. The training data (MNIST, Fashion-MNIST, CIFAR-10) keep their own licenses.
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/pretrained"))
    parser.add_argument("--repo", default=os.environ.get("VAE_PRETRAINED_REPO", DEFAULT_REPO))
    parser.add_argument("--private", action="store_true", help="create the repo as private")
    parser.add_argument("--allow-smoke", action="store_true", help="upload smoke-test models")
    parser.add_argument("--dry-run", action="store_true", help="write README.md, do not upload")
    args = parser.parse_args()

    root = args.artifacts
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        print(f"{manifest_path} not found: run scripts/train_pretrained.py first.")
        return 1
    try:
        manifest = validate_manifest(json.loads(manifest_path.read_text()))
        check_files(root, manifest)
    except (ManifestError, json.JSONDecodeError) as exc:
        print(f"Invalid artefacts: {exc}")
        return 1
    smoke = [n for n, m in manifest["models"].items() if m["config"].get("smoke")]
    if smoke and not args.allow_smoke:
        print(f"Smoke-test models in the folder: {smoke}. Retrain them or pass --allow-smoke.")
        return 1

    (root / "README.md").write_text(model_card(manifest))
    print(f"Model card written to {root / 'README.md'} ({len(manifest['models'])} models).")
    if args.dry_run:
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN to a Hugging Face write token.")
        return 1
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=token)
    try:
        api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
        commit = api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=str(root),
            commit_message=f"Upload {len(manifest['models'])} pretrained models",
        )
    except (HfHubHTTPError, OSError) as exc:
        print(f"Upload failed: {exc}")
        return 1
    print(f"Uploaded to https://huggingface.co/{args.repo} ({commit.oid[:8]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
