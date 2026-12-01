# diffusion-playground

<p align="center">
<img src="ddpm/figures/samples.png">
</p>

My playground for learning diffusion models. I implement the papers one by one, roughly in the order they came out, in plain PyTorch on 64×64 CelebA faces, and train everything on my MacBook (M5 Pro). Each folder is one paper with a README that walks through it.

```bash
uv run python -m shared.data    # download CelebA once (1.4 GB)
uv run python -m ddpm.train     # ~12 h; ddim, consistency and editing reuse this model
```

So far:

- [x] [DDPM](ddpm/)
- [x] [DDIM](ddim/)
- [x] [Flow matching](flow_matching/)
- [x] [Consistency models](consistency/)
- [x] [Editing](editing/): inversion, SDEdit, RePaint
- [x] [Classifier-free guidance](guidance/)
- [x] [Latent diffusion](latent_diffusion/)
- [x] [DiT](dit/): a transformer instead of the UNet

## DDPM

![](ddpm/figures/denoising.png)

Three faces being generated, with the network's guess of the final face under each step. A blurry average face shows up around step 700 and the rest is detail. The loss looks flat after the first few thousand iterations, but the faces kept getting better until 80k, so I stopped looking at the loss.

## DDIM

![](ddim/figures/steps.png)

Same network, no retraining. Take out the random part of each step (`eta = 0`) and the same noise gives the same face at any number of steps, and 20 steps look like 1000.

## Flow matching

![](flow_matching/figures/trajectories.png)

Train on straight lines from noise to data instead of DDPM's curve. On 2D points you can see it: DDIM's paths bend, flow matching's are nearly straight, so 5 big steps still land close.

![](flow_matching/figures/steps.png)

On faces, flow matching is clean, if soft, at 5 steps where DDIM is still grainy. What surprised me: the two separately trained models turn the same noise into almost the same face.

## Consistency models

![](consistency/figures/steps.png)

Distil the DDPM into a model that jumps straight to the end. One network call gives a soft version of what 20 DDIM steps make. More steps didn't help here; the face just drifts.

## Editing

![](editing/figures/sdedit.png)

No training, just the DDPM used differently. SDEdit: noise a rough painting part of the way, then denoise it into a face. A little noise keeps the painting but looks smeared; a lot gives a realistic face that has forgotten the painting.

## Classifier-free guidance

![](guidance/figures/attributes.png)

A DDPM that also gets six CelebA labels (man, smiling, glasses, blond, black hair, hat), hidden 10% of the time in training. At sampling it is asked with and without the label and pushed further along the difference. Each row is one noise: pose, lighting and background stay, and mostly the person too; the asked-for part changes. Turn the push up too far and the colours burn out.

## Latent diffusion

![](latent_diffusion/figures/compare.png)

Squeeze each face into a 3×16×16 latent with a small autoencoder, run the same DDPM there, decode at the end. 16× fewer numbers: training took 2 hours instead of 12 (plus 2 for the autoencoder), and sampling is 4× faster. The price is softness: with only an L1 loss the decoder smooths away skin and hair texture.

## DiT

![](dit/figures/compare.png)

Swap the latent UNet for a small transformer: cut the latent into 2×2 patches, treat them as 64 tokens, and feed in the step through adaLN-Zero. Same latents, same loss, same sampler. It trains and samples twice as fast as the UNet, and the same noise usually gives the same face.

## Notes

- I had a seed bug: drawing the fixed sample grid reset the training RNG, so every 2000 iterations reused the same batches (the sawtooth in [`loss.png`](ddpm/figures/loss.png)). Fixed, but the DDPM here is from that run.
- PyTorch on `mps` is slow for convs; bf16 autocast was the only thing that helped (~1.4×).
- Works on Apple silicon, CUDA or CPU. Checkpoints go to `runs/`, not committed.

Code is MIT. CelebA is for non-commercial research only and isn't included.
