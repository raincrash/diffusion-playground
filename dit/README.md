# DiT

Peebles & Xie, [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748), 2022.

Every model so far predicts the noise with a UNet: convolutions, down to small resolutions and back up, with attention only at a few levels. DiT replaces it with a plain transformer, like a ViT. Nothing else changes: here it is trained on the same latents, with the same loss and sampler, as [latent diffusion](../latent_diffusion/). Stable Diffusion 3, Flux and Sora build on DiT-style transformers.

## The idea

**Patches become tokens.** The 3 x 16 x 16 latent is cut into 2 x 2 patches: 64 patches of 2 x 2 x 3 = 12 numbers. A linear layer turns each into a token of 256 numbers, and a learned position embedding says where it sits.

![patches](figures/patches.png)

**A stack of transformer blocks.** Each token attends to all the others, then goes through a small MLP, 6 times. Unlike in the UNet, every block sees the whole latent at full resolution.

**The step `t` enters through adaLN-Zero** (Section 3.2). From the time embedding `c`, each block computes six vectors, and uses them around its two parts:

```
shift1, scale1, gate1, shift2, scale2, gate2 = Linear(c)

x = x + gate1 * attention( norm(x) * (1 + scale1) + shift1 )
x = x + gate2 * mlp(       norm(x) * (1 + scale2) + shift2 )

  norm     LayerNorm without its own learned scale and shift: those come from t instead
  gate     how much of each branch is added; Linear starts at zero, so every gate starts at 0
```

Because every gate starts at 0, every block starts as "do nothing", and the network grows into its depth. The paper tried other ways to feed in `t` (as extra tokens, through cross-attention, plain adaLN without the zero init); adaLN-Zero was clearly best (its Figure 5).

**Tokens back into patches.** A last linear layer turns each token into its 2 x 2 x 3 patch, and the patches go back into a 16 x 16 grid: the predicted noise.

## How it differs from the latent UNet

| | [Latent UNet](../latent_diffusion/) | DiT |
|---|---|---|
| Network | convolutions, 16 → 8 → 4 and back, attention at 16x16 and 8x8 | 6 transformer blocks on 64 tokens |
| Parameters | 6.6M | 7.4M (2.5M of them in adaLN) |
| How `t` gets in | added to the features in every ResBlock | adaLN-Zero: scale, shift and gate in every block |
| Training speed on an M5 Pro | 13 iterations/s | 26 iterations/s |
| Everything else | the same autoencoder, latents, DDPM loss, DDIM sampler, 80k iterations at batch 64 | the same |

## The code

[`dit.py`](dit.py) is the whole network:

| Paper | Code | What it does |
|---|---|---|
| Section 3.2, patchify (Figure 4) | `DiT.patchify`, `DiT.pos` | 2 x 2 patches → tokens, plus where each sits |
| Section 3.2, adaLN-Zero block (Figure 3) | `Block`, `modulate` | attention and MLP, scaled, shifted and gated by `t` |
| Section 3.2, transformer decoder | the end of `DiT.forward` | tokens → patches → the predicted noise |

[`train.py`](train.py) is [latent diffusion's training loop](../latent_diffusion/train.py) with `DiT` in place of the UNet; it reuses the autoencoder and the encoded latents. [`figures.py`](figures.py) draws the figures on this page.

```bash
uv run python -m dit.train      # 80k iterations, under an hour on an M5 Pro; needs latent_diffusion's autoencoder
uv run python -m dit.figures
```

## What to look at

**Samples** (`samples.png`). 32 faces after 80k iterations, 50 DDIM steps, decoded. Almost all of them (28 of 32) are the same people as in [latent diffusion's samples](../latent_diffusion/figures/samples.png), which start from the same noise: two different networks, trained separately, mostly turn the same noise into the same face (as DDPM and flow matching did).

![samples](figures/samples.png)

**UNet vs DiT** (`compare.png`). The same 8 noises through both. Five or six of the eight keep the same face, hair and background. DiT's are a little rougher in places (the second face's mouth), and the third and fourth come out as different people. DiT samples twice as fast: 26 ms per face against 51 (a batch of 8, decoder included; in batches of 16 the UNet takes 32, see latent diffusion).

![compare](figures/compare.png)

**Training loss** (`loss.png`). Both on the same latents, averaged over 5000 iterations. DiT starts higher and catches up by about 20k; from there neither stays lower for long.

![loss](figures/loss.png)

So at this size, a transformer does as well as a UNet and runs twice as fast on 64 tokens. The paper's real point is what happens when you make it bigger: its FID keeps improving as the model gets more compute (its Figure 2), which is why the big models moved to transformers.

## Simplifications and limits

**Same as the paper.**

- Patchify with `p = 2`, the smallest patch the paper tried and its best (more tokens, more compute).
- adaLN-Zero blocks, with zero-initialised modulation and output layers, LayerNorm without its own affine, MLP ratio 4 with GELU.
- Diffusion in the latent space of an autoencoder, with noise prediction.

**Different or scaled down.**

| | Paper | Here |
|---|---|---|
| Data | ImageNet 256 x 256, class-conditional (with guidance) | CelebA 64 x 64, unconditional |
| Latents | Stable Diffusion's autoencoder, 4 x 32 x 32 | latent diffusion's, 3 x 16 x 16 |
| Model | DiT-S to DiT-XL, 33M to 675M, 12 to 28 blocks | 7.4M: dim 256, 6 blocks, 4 heads |
| Position embedding | fixed 2D sine-cosine | learned |
| Output | the noise and a learned variance | the noise only |
| Training | 400k+ iterations at batch 256, AdamW lr 1e-4, EMA 0.9999 | 80k at batch 64, Adam lr 2e-4, EMA 0.9995, as the UNet |

**Where it falls short.**

- One small size, so the scaling result, the paper's main point, is not shown here.
- Judged by eye; no FID.

**Next:** none yet.
