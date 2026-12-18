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
- A guided tour in six pages, written for newcomers: the latent map (click a point to decode it),
  morphing between two images, the β trade-off, live training on CPU in 10–60 s, then the maths.
  It runs on 30 pretrained models, so every page is instant.
- β sets the rate–distortion trade-off: on MNIST at latent dim 16, going from β = 0.5 to β = 10
  divides the KL by 6 (33.93 → 5.70 nats) and multiplies the test MSE by 4 (0.0080 → 0.0335);
  σ-VAE reconstructs best in every setting, at the highest KL ([results/metrics.md](results/metrics.md)).
  On CIFAR-10, latent dim 128 instead of 16 divides its test MSE by 3.6 (0.0164 → 0.0046).

![Home page: a test digit, its two-number code and the drawing decoded from it](img/app/home.png)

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

![Timeline of generative models, 2014–2020: VAE, GAN, PixelCNN, β-VAE, diffusion models, σ-VAE](img/frise.png)

### Decoders

The decoder outputs the mean x̂ = f(z) of a likelihood p(x | z); the reconstruction term is its
negative log-likelihood. **All models here have a Gaussian decoder**, and the images shown are
decoder means, not draws from p(x | z).

| Model | Decoder | Reconstruction term |
|---|---|---|
| VAE, β-VAE | Gaussian, fixed variance | ‖x − x̂‖², i.e. σ² = 1/2 (pixels in [-1, 1]) |
| σ-VAE | Gaussian, one variance for all pixels, set to the batch MSE at each step | (D/2) · (log 2πσ̂² + 1) |

Dividing the β-VAE loss by β gives ‖x − x̂‖² / (2σ²) + KL with σ² = β/2: β and the decoder variance
play the same role. A VAE with β = 1 treats errors up to σ ≈ 0.35 (pixels in [0, 1]) as noise,
one reason for the blur on CIFAR-10. The σ-VAE lowers σ² as reconstructions improve.

![Images from a Gaussian VAE (β = 1), β-VAEs with β from 10⁻¹ to 10⁻⁵ and the σ-VAE on CelebA, SVHN, CIFAR and BAIR, from Rybkin et al. (2021)](img/vae_results.png)

*Figure from O. Rybkin, K. Daniilidis, S. Levine,
[Simple and Effective VAE Training with Calibrated Decoders](https://arxiv.org/abs/2006.13202),
ICML 2021, © the authors. Not produced by this repository. Lowering β (i.e. σ²) sharpens the
images until they break down; the σ-VAE finds a calibrated variance without tuning β.*

The code also has two decoders that the pretrained grid and the app do not use:

- **Laplace** (L1 error, often sharper edges): `recon_loss_type="l1"` for `BetaVAE`, `"laplace"`
  for `SigmaVAE`;
- **Bernoulli** (binary cross-entropy): `recon_loss_type="bce"` for `BetaVAE`. Pixels and decoder
  output are mapped from [-1, 1] to [0, 1] inside the loss; since (tanh(a) + 1)/2 = sigmoid(2a),
  this is a Bernoulli decoder with logits 2a. On grey levels it is not a normalised likelihood.

Other decoders, not implemented:

- continuous Bernoulli, a Bernoulli normalised for values in [0, 1] (Loaiza-Ganem & Cunningham, 2019);
- Gaussian with a per-pixel variance predicted by the decoder;
- discretised logistic mixture over the 256 pixel levels (Salimans et al., 2017), used by NVAE and VDVAE;
- autoregressive decoders such as PixelCNN (PixelVAE, Gulrajani et al., 2017): sharp, but a strong
  decoder can ignore z (posterior collapse).

## The app

The app is a short tour for people new to VAEs (first-year students, AI enthusiasts), in plain
words; each page has a "For the curious" section with the details. Light and dark themes.

| Page | What it shows |
|---|---|
| Home | One digit, its 2-number code and the drawing decoded from it; new digits, clothes or photos on demand |
| The map | The 10,000 test images at their 2-D code (VAE, latent dim 2); click a point to decode it; the decoder over a 12 × 12 grid |
| Morphing | A straight walk between the codes of two test images, animated or step by step, drawn on the map |
| The trade-off | One β slider (0.5, 1, 4, 10) or the σ-VAE: same reconstructions, samples and map, and the MSE–KL curve |
| Train it | A small conv model trained live on 5,000 MNIST or Fashion-MNIST images, 30 s by default (60 s at most), next to the pretrained model with the same settings |
| How it works | ELBO, reparameterisation, β-VAE, σ-VAE, decoder likelihoods, the metrics of all 30 models, papers |

Everything except live training is decoded on the server CPU from pretrained models, a few
milliseconds per pass. Live training keeps its result in the session only; "Stop" keeps the
partial result.

| | |
|---|---|
| ![The map: MNIST test set at its 2-D code, one point clicked and decoded](img/app/map.png) | ![Morphing from a 0 to a 1 through the latent map](img/app/morph.png) |
| ![The trade-off at β = 4: reconstructions, samples, latent map](img/app/tradeoff.png) | ![Live training after 30 s on CPU](img/app/train.png) |

Weights and precomputed artefacts live on the Hugging Face Hub
([LylianChallier/vae-explorer-pretrained](https://huggingface.co/LylianChallier/vae-explorer-pretrained)),
not in git. The app downloads them once and caches them.

## Results

30 models, trained once on an Apple M4 (MPS) with the grid of `configs/pretrained.yaml`. Each cell
is test MSE / test KL: MSE per pixel with pixels in [0, 1], KL in nats per image.

| Model | MNIST, latent dim 16 | Fashion-MNIST, latent dim 16 | CIFAR-10, latent dim 16 | CIFAR-10, latent dim 128 |
|---|---|---|---|---|
| β-VAE, β = 0.5 | 0.0080 / 33.93 | 0.0112 / 27.82 | 0.0166 / 36.23 | 0.0071 / 105.44 |
| VAE (β = 1) | 0.0096 / 26.24 | 0.0125 / 19.73 | 0.0171 / 29.59 | 0.0095 / 66.73 |
| β-VAE, β = 4 | 0.0193 / 12.42 | 0.0197 / 8.65 | 0.0191 / 17.80 | 0.0164 / 23.25 |
| β-VAE, β = 10 | 0.0335 / 5.70 | 0.0274 / 4.61 | 0.0232 / 10.46 | 0.0230 / 10.74 |
| σ-VAE | 0.0067 / 56.04 | 0.0094 / 49.33 | 0.0164 / 48.06 | 0.0046 / 283.36 |

All 30 models, with test loss, epochs and training time: [results/metrics.md](results/metrics.md),
generated from the manifest by `scripts/make_figures.py`.

![Test MSE against KL as β grows, latent dim 16](img/results/beta_tradeoff.png)

- In all six dataset/latent settings, raising β lowers the KL and raises the MSE monotonically:
  less information in the code, blurrier reconstructions. From β = 0.5 to β = 10 the MSE grows ×4
  on MNIST (latent dim 16) and only ×1.4 on CIFAR-10 (latent dim 16), where every model is blurry.
- σ-VAE learns the decoder variance instead of fixing it. At the end of training σ̂² is about the
  MSE in [-1, 1] units, i.e. 4 × the test MSE above; with σ² = β/2 (see [Decoders](#decoders)) it
  behaves like a β-VAE with β ≈ 8 × MSE, about 0.05 on MNIST (latent dim 16) and 0.04 on CIFAR-10
  (latent dim 128). Hence the lowest MSE and the highest KL in all six dataset/latent settings. The
  gap is clear at latent dim 16 on MNIST and Fashion-MNIST and at latent dim 128 on CIFAR-10,
  marginal elsewhere (0.0164 against 0.0166 on CIFAR-10 at latent dim 16).
- On CIFAR-10 the latent dimension is the bottleneck: at latent dim 16 the VAE and β-VAE models
  stop early with train and test losses almost equal. Going to latent dim 128 divides the MSE by
  1.8 for the VAE and by 3.6 for σ-VAE, but hardly helps β = 4 and β = 10: their KL barely grows
  (10.46 → 10.74 at β = 10), so the extra dimensions stay close to the prior. Wider conv layers
  (64-128-256) gave no gain for the VAE in a short test.
- Every model stopped by early stopping on the test loss, before the 100-epoch cap.

![MNIST, latent dim 16: test images and reconstructions of each model](img/results/mnist_z16_reconstructions.png)

![CIFAR-10, latent dim 128: test images and reconstructions of each model](img/results/cifar10_z128_reconstructions.png)

![MNIST, latent dim 2: posterior means of the test set, three classes highlighted](img/results/mnist_z2_latent_maps.png)

Other grids (samples, Fashion-MNIST, CIFAR-10 at latent dim 16) are in [img/results/](img/results/).
Samples from the prior stay blurry on CIFAR-10 for every model: a Gaussian decoder averages
over details the code does not carry.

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
β ∈ {0.5, 4, 10} and σ-VAE; latent dim 2 and 16 (MNIST, Fashion-MNIST), 16 and 128 (CIFAR-10).
Seeds are fixed, the device is picked automatically (mps > cuda > cpu), and each run stops early on
the test loss (at most 100 epochs). On an Apple M4 (MPS) one epoch takes about 5 s on MNIST and
Fashion-MNIST, 7 s on CIFAR-10 at latent dim 16 and 8–12 s at latent dim 128; the 30 models take
about 2 hours (126 min of training in total). `--only "mnist-*"` trains a subset (repeatable),
`--skip-existing` resumes, `--smoke` runs one tiny model in a few seconds.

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
app.py                         Streamlit entry point: top navigation over the pages
app_pages/                     the six pages (home, latent_map, morph, tradeoff, train, how)
vae_explorer/
  models.py                    BetaVAE, SigmaVAE (shared conv encoder/decoder)
  data.py                      datasets as in-memory tensors in [-1, 1]
  train.py                     train loop: early stopping, time budget, stop callback
  pretrained.py                manifest, Hub download with checksums, cached loading
  ui.py                        shared page helpers: model loading, decoding, layout, footer
  viz.py                       image grids and Plotly figures (light and dark)
scripts/
  train_pretrained.py          offline training of the grid
  make_figures.py              README figures and results/metrics.md
  upload_pretrained.py         upload to the Hub (owner only)
configs/pretrained.yaml        the grid
tests/                         pytest suite (CPU, no download)
docs/                          Sphinx API docs (uv run --group docs sphinx-build docs/source docs/_build)
img/                           app illustrations, app/ screenshots, results/ README figures
results/metrics.md             metrics of the pretrained models (generated)
```

## References

- D. P. Kingma, M. Welling. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). ICLR 2014.
- I. Higgins et al. [β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework](https://openreview.net/forum?id=Sy2fzU9gl). ICLR 2017.
- O. Rybkin, K. Daniilidis, S. Levine. [Simple and Effective VAE Training with Calibrated Decoders](https://arxiv.org/abs/2006.13202). ICML 2021.
- G. Loaiza-Ganem, J. P. Cunningham. [The continuous Bernoulli: fixing a pervasive error in variational autoencoders](https://arxiv.org/abs/1907.06845). NeurIPS 2019.
- T. Salimans et al. [PixelCNN++: Improving the PixelCNN with Discretized Logistic Mixture Likelihood and Other Modifications](https://arxiv.org/abs/1701.05517). ICLR 2017.
- I. Gulrajani et al. [PixelVAE: A Latent Variable Model for Natural Images](https://arxiv.org/abs/1611.05013). ICLR 2017.

## License

[MIT](LICENSE). MNIST, Fashion-MNIST and CIFAR-10 keep their own licenses.
