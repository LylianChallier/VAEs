"""How it works: the maths, the decoders, the papers and the metrics of every pretrained model."""

from __future__ import annotations

import streamlit as st

from vae_explorer import pretrained as pt
from vae_explorer import ui
from vae_explorer.data import get_info

KIND_LABEL = {"vae": "VAE", "betavae": "β-VAE", "sigmavae": "σ-VAE"}
PAPERS = [
    (
        "Auto-Encoding Variational Bayes",
        "D. P. Kingma, M. Welling, ICLR 2014",
        "https://arxiv.org/abs/1312.6114",
    ),
    (
        "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework",
        "I. Higgins et al., ICLR 2017",
        "https://openreview.net/forum?id=Sy2fzU9gl",
    ),
    (
        "Simple and Effective VAE Training with Calibrated Decoders",
        "O. Rybkin, K. Daniilidis, S. Levine, ICML 2021",
        "https://arxiv.org/abs/2006.13202",
    ),
]

ui.title(
    "📖 How it works",
    "The maths behind the pages, for those who want it. The code, the training script and "
    f"the results are in the <a href='{ui.REPO_URL}'>GitHub repository</a>.",
)

st.subheader("The model")
st.markdown(
    """
A **variational autoencoder** (VAE) is a generative model. An autoencoder compresses an image
into a low-dimensional code (encoder) and rebuilds it from that code (decoder). A VAE makes the
code random: the encoder outputs a distribution q(z | x) = N(μ(x), σ²(x)), and the decoder maps any
sample z to an image. Drawing z from the prior N(0, I) and decoding it creates new images.
"""
)
st.image("img/vae_illustration.png", caption="Encoder, latent distribution and decoder.")
st.markdown(
    """
**Loss.** Training maximises the evidence lower bound (ELBO), i.e. minimises a reconstruction
term plus the Kullback–Leibler divergence that pulls q(z | x) towards the prior:
"""
)
st.latex(
    r"\mathcal{L}(x) = \underbrace{-\mathbb{E}_{q(z|x)}[\log p(x|z)]}_{\text{reconstruction}}"
    r" + \beta \, \mathrm{KL}\big(q(z|x)\,\|\,\mathcal{N}(0, I)\big)"
)
st.markdown(
    """
**Reparameterisation trick.** Sampling is not differentiable, so z is written
z = μ + σ ⊙ ε with ε ~ N(0, I): the randomness moves to ε and gradients flow through μ and σ.
"""
)
st.image("img/reparam.png", caption="Reparameterisation trick.")

st.subheader("β-VAE and σ-VAE")
st.markdown(
    """
**β-VAE** (Higgins et al., 2017) weights the KL term by β. β > 1 pushes the code towards the
prior: a more regular, more disentangled latent space, at the cost of blurrier reconstructions.
β < 1 favours reconstruction. β = 1 is the standard VAE.

**σ-VAE** (Rybkin et al., 2021) uses a Gaussian likelihood whose variance σ² is not fixed but
computed analytically as the mean squared error. The reconstruction term becomes a proper
log-likelihood, which balances it against the KL term without tuning β.
"""
)

st.subheader("The decoder likelihood")
st.markdown(
    """
The decoder outputs the mean x̂ = f(z) of a distribution p(x | z) over the pixels, and the
reconstruction term is its negative log-likelihood. Every pretrained model has a **Gaussian
decoder**; images are scaled to [-1, 1] and the decoder ends with tanh. The images shown are
decoder means x̂, not draws from p(x | z).

- *VAE and β-VAE: fixed variance.* The summed squared error is −log p(x | z) up to a constant
  for σ² = 1/2. Dividing the loss by β shows that a β-VAE is a VAE with σ² = β/2: β and the
  decoder variance play the same role. With β = 1 the model treats errors up to σ ≈ 0.35
  (pixels in [0, 1]) as noise, one reason for the blur on CIFAR-10.
"""
)
st.latex(
    r"\|x - \hat x\|^2 + \beta\,\mathrm{KL}"
    r" = \beta \Big[\frac{\|x - \hat x\|^2}{2\sigma^2} + \mathrm{KL}\Big],"
    r"\qquad \sigma^2 = \beta / 2"
)
st.markdown(
    """
- *σ-VAE: one learned variance.* σ² is shared by all pixels and set at each step to its
  maximum-likelihood value, the batch MSE. It shrinks as reconstructions improve, like a β that
  decreases during training.
"""
)
st.latex(
    r"-\log p(x|z) = \tfrac{D}{2}\big(\log 2\pi\hat\sigma^2 + 1\big),"
    r"\qquad \hat\sigma^2 = \tfrac{1}{D}\|x - \hat x\|^2 \text{ (batch mean)}"
)
with st.expander("Other decoders"):
    st.markdown(
        """
- **Laplace** (L1 error), with a fixed or shared scale: often sharper edges than the Gaussian.
  The code has it (`recon_loss_type="l1"` for the β-VAE, `"laplace"` for the σ-VAE).
- **Bernoulli** (binary cross-entropy) for binary images; on grey levels it is not a normalised
  likelihood. The code has it (`recon_loss_type="bce"` for the β-VAE, pixels mapped to [0, 1]).
  The **continuous Bernoulli** (Loaiza-Ganem & Cunningham, 2019) fixes this for values in [0, 1].
- **Gaussian with a per-pixel variance** predicted by the decoder.
- **Discretised logistic mixture** over the 256 pixel levels (Salimans et al., 2017), used by
  NVAE and VDVAE.
- **Autoregressive decoders** such as PixelCNN (PixelVAE, Gulrajani et al., 2017): sharp images,
  but a strong decoder can ignore z (posterior collapse).
"""
    )

st.subheader("Where VAEs sit")
st.image("img/frise.png", caption="Timeline of generative models, 2014–2020.")

st.subheader("The pretrained models")


@st.fragment
def metrics_table() -> None:
    try:
        manifest = pt.cached_manifest()
    except (pt.PretrainedUnavailable, pt.ManifestError) as exc:
        st.warning(f"The pretrained models are unavailable right now ({exc}).")
        return
    order = {"mnist": 0, "fashion-mnist": 1, "cifar10": 2}
    kinds = {"vae": 0, "betavae": 1, "sigmavae": 2}
    entries = sorted(
        manifest["models"].items(),
        key=lambda kv: (
            order.get(kv[1]["dataset"], 9),
            kv[1]["latent_dim"],
            kinds[kv[1]["kind"]],
            kv[1]["beta"],
        ),
    )
    rows = []
    for name, e in entries:
        m = e["metrics"]
        model = KIND_LABEL[e["kind"]]
        if e["kind"] == "betavae":
            model += f" β={e['beta']:g}"
        rows.append(
            {
                "dataset": get_info(e["dataset"]).title,
                "model": model,
                "latent dim": e["latent_dim"],
                "test MSE": m["test_mse"],
                "test KL": m["test_kl_loss"],
                "epochs": m["epochs_run"],
                "train time (min)": m["train_time_s"] / 60,
                "name": name,
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "test MSE": st.column_config.NumberColumn(format="%.4f"),
            "test KL": st.column_config.NumberColumn(format="%.2f"),
            "train time (min)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        f"{len(rows)} models, trained once offline with early stopping on the test loss. "
        "MSE per pixel with pixels in [0, 1], KL in nats per image, both on the full test set. "
        f"Weights and artefacts: [Hugging Face](https://huggingface.co/{pt.repo_id()})."
    )


metrics_table()

st.subheader("Papers")
for paper, authors, url in PAPERS:
    st.markdown(f"- [{paper}]({url}), {authors}.")

st.subheader("Go further")
st.markdown(
    f"Clone the [repository]({ui.REPO_URL}) to run the app locally, retrain the pretrained models "
    "(about two hours on an Apple-silicon laptop) or try other decoders. Everything runs with "
    "`uv`: `uv sync && uv run streamlit run app.py`."
)

st.divider()
st.page_link(ui.PAGES["home"], label="← Back to the start")
