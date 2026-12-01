# Latent diffusion

Rombach, Blattmann, Lorenz, Esser & Ommer, [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), 2021.

Every step so far runs diffusion on pixels: 12,288 numbers per face, and the network looks at all of them at every step. Most of those numbers are detail a small autoencoder can rebuild on its own. Latent diffusion first compresses the face into a much smaller *latent*, runs [DDPM](../ddpm/) there, and decodes the result back to pixels at the end. Stable Diffusion is a latent diffusion model.

## The idea

**Two models, trained one after the other.**

1. An **autoencoder** squeezes a face into a small grid of numbers and back. Here a 3 x 64 x 64 face becomes a 3 x 16 x 16 latent: 768 numbers instead of 12,288, 16 times fewer. It is trained once, with a plain reconstruction loss, and then frozen.
2. A **diffusion model** learns to generate latents. It is DDPM, unchanged: the same schedule, the same loss, the same UNet code, just fed 16 x 16 latents instead of 64 x 64 faces.

To make a face: start from noise of the latent's shape, denoise it with DDIM into a latent, and run the decoder once.

![image to latent to image](figures/autoencoder.png)

The middle row is what the diffusion model sees instead of a face. Its 3 channels are shown as red, green and blue; they are not colours, just three numbers per position.

**The autoencoder** (Section 3.1) is a VAE: the encoder gives, for each latent number, a mean and a variance, and `z` is drawn from that Gaussian.

```
mean, logvar = E(x)                           encoder: face -> two 3 x 16 x 16 grids
z = mean + exp(logvar / 2) * eps              a sample from N(mean, var): the "reparameterisation trick"
x_rec = D(z)                                  decoder: latent -> face

loss = sum |x - x_rec|  +  beta * KL
KL   = sum 0.5 * (mean^2 + var - 1 - log var)

  x         a face, pixels in [-1, 1]
  E, D      the encoder and the decoder (vae.py)
  eps       Gaussian noise of the latent's shape
  |x - x_rec|   L1 reconstruction error, summed over the 12,288 pixel values
  KL        how far each latent's Gaussian is from N(0, 1), summed over the 768 latent numbers
  beta      the KL weight: 1e-6
```

`beta` is tiny on purpose. The paper wants an autoencoder that compresses only mildly, keeps detail, and leaves the hard work, modelling which latents look like faces, to the diffusion model. The KL term only keeps a little noise in `z`, so the decoder learns to handle nearby latents too and the latent space is smooth. A big `beta` would push every face towards the same Gaussian and blur the reconstructions.

**The scale factor.** Because the KL is so weak, the latents don't end up with variance 1. But DDPM's schedule assumes they do: at step `t` it mixes `sqrt(alpha_bar_t)` of the data with `sqrt(1 - alpha_bar_t)` of unit noise. Here the raw latents have a std of about 1.8, so for much of the schedule the noise would be too weak next to them. So they are divided by their std, measured once on the data (Appendix D.1):

```
scale = 1 / std(z)                            measured on 10,000 latents (5,000 faces and their mirror images)
z0 = scale * z                                what DDPM trains on: std about 1
```

**Diffusion on z instead of x.** Everything from DDPM carries over with `x0` replaced by `z0`:

```
z_t  = sqrt(alpha_bar_t) * z0 + sqrt(1 - alpha_bar_t) * eps      DDPM's Eq. 4, on latents
loss = || eps - eps_theta(z_t, t) ||^2                           DDPM's Algorithm 1, on latents

face = D(DDIM(noise) / scale)                                    generate: 50 DDIM steps, then decode once
```

## How it differs from DDPM

| | [DDPM](../ddpm/) | Latent diffusion |
|---|---|---|
| Diffuses | pixels, 3 x 64 x 64 | latents, 3 x 16 x 16 (16x fewer numbers) |
| Models | one UNet, 9.0M | autoencoder 2.6M + UNet 6.6M |
| Training | one run, 80k iterations, ~12 hours | two runs: the autoencoder (50k, ~2 hours), then DDPM on its latents (80k, ~2 hours) |
| Network input per step | 64 x 64 | 16 x 16 |
| UNet levels | 64 → 32 → 16 → 8, attention at 16x16 | 16 → 8 → 4, attention at 16x16 and 8x8 |
| Sampling | DDIM on pixels | DDIM on latents, then one decoder call |
| Sharpest detail it can make | the pixels themselves | what the decoder can rebuild |

The diffusion maths is identical; [`ldm.py`](ldm.py) imports DDPM's schedule, `predict_x0` and DDIM's timesteps. The one change in the sampler: DDIM clips its result to [-1, 1], which is right for pixels but not for latents (their std is 1, so a third of the values lie beyond ±1), so `ldm.py` has its own short copy of the DDIM loop without the clip.

## The code

| Paper | Code | What it does |
|---|---|---|
| Section 3.1, autoencoder | `VAE` in [`vae.py`](vae.py) | encoder `E` (64 → 32 → 16) and decoder `D` (16 → 64) |
| Section 3.1, "KL-reg." | `sample_z`, `kl`, `loss` in [`vae.py`](vae.py) | reparameterisation, KL to N(0, 1), L1 + `beta` * KL |
| Appendix D.1, rescaling | `scale_factor` in [`ldm.py`](ldm.py) | 1 / std of the latents |
| Eq. 2 (the LDM objective) | `ddpm.loss` on `ldm.get_batch` latents, in [`train.py`](train.py) | DDPM's loss, on `z` instead of `x` |
| Sampling | `ddim_latents`, `sample` in [`ldm.py`](ldm.py) | DDIM on latents, then decode |

[`train_vae.py`](train_vae.py) trains the autoencoder. [`train.py`](train.py) encodes every face (and its mirror image) once into `runs/latent_diffusion/latents.pt`, computes the scale factor, and trains DDPM on the latents. [`figures.py`](figures.py) draws the figures on this page.

```bash
uv run python -m latent_diffusion.train_vae    # 50k iterations, ~2 hours on an M5 Pro
uv run python -m latent_diffusion.train        # 80k iterations, ~2 hours (pixel DDPM: ~12)
uv run python -m latent_diffusion.figures
```

## What to look at

**Face → latent → face** (`autoencoder.png`, above). The autoencoder ends at a mean error of 5.4 out of 255 per pixel. The faces come back close, but softer: hair strands, eye makeup and skin texture get smoothed, while the shape of the face, the pose and the lighting survive, and even the "XT" behind the fourth face. The latent itself is a tiny face: a green face, usually on a purple background, because the encoder keeps the layout of the image and only squeezes it.

**Samples** (`samples.png`). 32 faces after 80k iterations, 50 DDIM steps each, decoded. About as good as [DDPM's](../ddpm/), but smoother: the skin looks airbrushed, because L1 alone teaches the decoder to average away fine texture. A few are broken (a colourful smeared face, a twisted mouth).

![samples](figures/samples.png)

**Latent vs pixel diffusion** (`compare.png`). The same 50 DDIM steps on both. Pixel DDPM takes 134 ms per face, latent diffusion 32 ms including the decoder, about 4x faster. Training was faster still: 13 iterations per second against DDPM's 2. Side by side, the latent faces are softer; the pixel faces are sharper but include a few more odd ones (a green-tinted face, a strange bald one).

![compare](figures/compare.png)

**Generating in latent space** (`denoising.png`). The latent being denoised (top two rows) and the network's guess of the clean latent (bottom two), each shown as a latent and decoded.

![denoising](figures/denoising.png)

- Decoding a noisy latent does not give a noisy face. It gives a mess of hair- and skin-like texture: the decoder only ever saw clean latents, so it draws what it knows. Only in the last two columns does the decoded `z_t` become a face.
- The guess of the clean latent is a face from `t = 795` on, but the person keeps changing until about `t = 591`: a curly-haired woman at `t = 897`, an older woman at `795`, then the boy it ends as.
- From `t = 387` on, little changes in the guess; the rest is detail.

## Simplifications and limits

**Same as the paper.**

- A KL-regularised autoencoder with downsampling factor `f = 4` and `c = 3` latent channels: the paper's "LDM-4" / "KL-f4" setting, which it finds a good balance between speed and quality. KL weight `1e-6` and the L1 reconstruction loss, as in its config.
- The diffusion model is plain DDPM (`T = 1000`, noise prediction), trained on samples `z ~ q(z | x)` (not just the mean), rescaled by `1 / std` of the latents.
- The autoencoder is trained first and frozen; the diffusion model never sees a pixel.

**Different or left out.**

- **No perceptual (LPIPS) or GAN loss** in the autoencoder. The paper adds both, so the decoder invents believable fine texture instead of averaging it away. Ours only has L1, so reconstructions, and therefore samples, are softer than the latent could carry. Every sample is limited by the decoder: diffusion can't add back detail the decoder never learned to draw.
- **3 latent channels**, because the shared UNet has 3 input channels built in. That matches the paper's KL-f4 model; Stable Diffusion uses `f = 8` and 4 channels (a 512 x 512 x 3 image becomes 64 x 64 x 4, 48x fewer numbers), more compression per position, so it needs an extra channel to keep enough detail. A nice side effect here: 3 channels can be shown as an RGB image.
- **64 x 64 is already small.** Pixel diffusion at 64 x 64 is cheap, so the gain here is only about 4x (see `compare.png`). The paper's point is high resolution: at 256 x 256 or 512 x 512 the pixel UNet becomes very expensive, while the latent stays small.
- DDPM's own linear schedule (`1e-4` to `0.02`); the paper's configs use `0.0015` to `0.0195`, linear in `sqrt(beta)`.
- **No conditioning.** The paper's cross-attention (Section 3.3), which lets text or class labels steer generation (the core of Stable Diffusion), is left out: these are unconditional faces.
- **Smaller everything**: the paper's CelebA-HQ LDM-4 (on its VQ-f4 autoencoder) diffuses 64 x 64 x 3 latents of 256 x 256 faces with a much larger UNet; here the latents are 16 x 16 x 3 and the UNet 6.6M. The autoencoder trains for 50k iterations at batch 64. Judged by eye, no FID.
- DDIM's final clip to [-1, 1] is dropped for latents (see above); the decoded face is clipped instead.

**Next:** [DiT](../dit/) keeps the latents and swaps the UNet for a transformer.
