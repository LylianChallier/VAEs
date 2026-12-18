# Variational Autoencoder Explorer: VAE, β-VAE and σ-VAE

[![Python](https://img.shields.io/badge/Python-3.10–3.12-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b.svg)](https://lylianchallier-vae.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/LylianChallier/VAEs/actions/workflows/ci.yml/badge.svg)](https://github.com/LylianChallier/VAEs/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/🤗-pretrained_models-ffd21e.svg)](https://huggingface.co/LylianChallier/vae-explorer-pretrained)

Extension of a Master 1 course project (Projet de Deep Learning, M1 Mathématiques & IA, Université
Paris-Saclay, with Mohamed Amine Grini): the original project covered a Streamlit app that trained
VAE, β-VAE and σ-VAE on MNIST and CIFAR-10 on demand; this version adds the pretrained models, live
training and the new interface.

**Live app: [lylianchallier-vae.streamlit.app](https://lylianchallier-vae.streamlit.app/)**
(free hosting: the first load can take a minute).

## TL;DR

- An interactive explorer for three variational autoencoders on MNIST, Fashion-MNIST and CIFAR-10.
- 25 pretrained models load instantly (latent maps, interpolation, traversals, side-by-side β);
  a second tab trains a small model live on CPU in 10–60 s.

## Models

All models share one convolutional encoder/decoder (`vae_explorer/models.py`). Pixels are scaled to
[-1, 1] and the decoder ends with tanh. The encoder outputs q(z | x) = N(μ(x), diag σ²(x)).

| Model | Loss per image | In one sentence |
|---|---|---|
| VAE (Kingma & Welling, 2014) | ‖x − x̂‖² + KL(q(z\|x) ‖ N(0, I)) | Reconstruction plus a KL term that keeps the code close to the prior. |
| β-VAE (Higgins et al., 2017) | ‖x − x̂‖² + β · KL(q(z\|x) ‖ N(0, I)) | β > 1 trades reconstruction for a more regular, more disentangled latent space. |
| σ-VAE (Rybkin et al., 2021) | (D/2) · (log 2πσ̂² + 1) + KL | A Gaussian likelihood whose variance σ̂² is computed analytically, so the reconstruction term is calibrated without tuning β. |

D is the number of pixel values per image and σ̂² the mean squared error over the batch (the
maximum-likelihood variance). The app also explains the reparameterisation trick and the ELBO
in its "How VAEs work" section.

## The app

- **Pretrained models.** Pick a dataset, model, latent dimension and β (only trained combinations
  are offered). Reconstructions and samples are precomputed; the latent map (all test points for
  latent dim 2, a 2-D PCA of 5,000 points for latent dim 16), interpolation, traversal and the β
  comparison are decoded live on CPU, a few milliseconds each.
- **Live training.** MNIST or Fashion-MNIST, a 5,000-image subset in memory, a small conv model,
  latent dim ≤ 16, a hard time budget (30 s by default, 60 s at most). The loss curve and the
  reconstructions update while it trains; "Stop" keeps the partial result. Nothing is saved on the
  server. When a pretrained model has the same settings, it is shown next to the live one.

Weights and precomputed artefacts live on the Hugging Face Hub
([LylianChallier/vae-explorer-pretrained](https://huggingface.co/LylianChallier/vae-explorer-pretrained)),
not in git. The app downloads them once and caches them.

## Run locally

```bash
git clone https://github.com/LylianChallier/VAEs.git
cd VAEs
uv sync
uv run streamlit run app.py
```

Without uv: `pip install -r requirements.txt && streamlit run app.py` (`requirements.txt` is
exported from `uv.lock`; on Linux it installs the CPU-only torch wheels). With `uv pip install`,
add `--index-strategy unsafe-best-match`, because the PyTorch index also hosts common packages.

| Variable | Default | Use |
|---|---|---|
| `VAE_PRETRAINED_LOCAL` | unset | Read the pretrained artefacts from this folder instead of the Hub. |
| `VAE_PRETRAINED_REPO` | `LylianChallier/vae-explorer-pretrained` | Hugging Face model repo. |
| `VAE_PRETRAINED_REVISION` | `main` | Branch, tag or commit of that repo. |
| `VAE_DATA_DIR` | `data/` | Where torchvision downloads MNIST, Fashion-MNIST and CIFAR-10. |

## Train the pretrained models yourself

```bash
uv run --group train python scripts/train_pretrained.py --config configs/pretrained.yaml
```

The grid is in `configs/pretrained.yaml`: MNIST, Fashion-MNIST and CIFAR-10; VAE, β-VAE with
β ∈ {0.5, 4, 10} and σ-VAE; latent dim 2 (MNIST, Fashion-MNIST) and 16. Seeds are fixed, the device is
picked automatically (mps > cuda > cpu), and each run stops early on the test loss. On an
Apple-silicon Mac (MPS) one epoch takes about 4.5 s on MNIST and 6.5 s on CIFAR-10; the full grid
of 25 models takes about 1 to 1.5 hours. `--only "mnist-*"` trains a subset, `--skip-existing`
resumes, `--smoke` runs one tiny model in a few seconds.

Each model writes to `artifacts/pretrained/<name>/` (e.g. `mnist-betavae-b4-z16`): weights in
safetensors (fp16 when the decoder output changes by less than 1e-3), config, metrics, loss
curves, latent means and PNG grids. `artifacts/pretrained/manifest.json` lists every file with its
SHA-256. Then:

```bash
uv run --group train python scripts/make_figures.py              # img/results/ and results/metrics.md
HF_TOKEN=... uv run python scripts/upload_pretrained.py          # owner only: push to the Hub
VAE_PRETRAINED_LOCAL=artifacts/pretrained uv run streamlit run app.py   # app on local artefacts
```

## Checks

```bash
uv sync --group dev
uv run ruff check .
uv run pytest -q
```

The tests run on CPU without downloads in a few seconds. They check shapes and finite losses for
both model classes, fixed-seed equality with the original model code, the training time budget,
the manifest schema, and loading a model through the same code path as the Hub download.

## Structure

```
app.py                         Streamlit entry point
vae_explorer/
  models.py                    BetaVAE, SigmaVAE (shared conv encoder/decoder)
  data.py                      datasets as in-memory tensors in [-1, 1]
  train.py                     train loop: early stopping, time budget, stop callback
  pretrained.py                manifest, Hub download with checksums, cached loading
  viz.py                       image grids and Plotly figures
scripts/
  train_pretrained.py          offline training of the grid
  make_figures.py              README figures and results/metrics.md
  upload_pretrained.py         upload to the Hub (owner only)
configs/pretrained.yaml        the grid
tests/                         pytest suite (CPU, no download)
docs/                          Sphinx API docs (uv run --group docs sphinx-build docs/source docs/_build)
img/                           figures used by the app and the README
```

## References

- D. P. Kingma, M. Welling. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). ICLR 2014.
- I. Higgins et al. [β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl). ICLR 2017.
- O. Rybkin, K. Daniilidis, S. Levine. [Simple and Effective VAE Training with Calibrated Decoders](https://arxiv.org/abs/2006.13202). ICML 2021.

## License

[MIT](LICENSE). MNIST, Fashion-MNIST and CIFAR-10 keep their own licenses.
