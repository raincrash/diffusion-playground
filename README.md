# diffusion-playground

Diffusion models from scratch, one paper at a time, to understand how they actually work. Plain PyTorch, 64×64 CelebA faces, everything trained on my MacBook (M5 Pro).

![samples](ddpm/figures/samples.png)

*Faces from pure noise: a 9M-parameter DDPM after 80k iterations (~12 h).*

## what's here

Each folder is one paper: the method in one short file, a training loop if it needs one, and a README that walks through it with figures. Same UNet and data everywhere, so the methods can be compared side by side.

| folder | paper | idea | sampling | training |
|---|---|---|---|---|
| [`ddpm/`](ddpm/) | [Ho et al. 2020](https://arxiv.org/abs/2006.11239) | add noise, learn to predict it, remove it step by step | 1000 steps | 80k it, ~12 h |
| [`ddim/`](ddim/) | [Song et al. 2020](https://arxiv.org/abs/2010.02502) | same network, sampled without randomness so steps can be skipped | 20–50 steps | none |
| [`flow_matching/`](flow_matching/) | [Lipman et al. 2022](https://arxiv.org/abs/2210.02747), [Liu et al. 2022](https://arxiv.org/abs/2209.03003) | straight-line paths from noise to face | 5–50 steps | 80k it, ~12 h |
| [`consistency/`](consistency/) | [Song et al. 2023](https://arxiv.org/abs/2303.01469) | distil the DDPM into a model that jumps to the face | 1 step | 40k it, ~8 h |
| [`editing/`](editing/) | [SDEdit](https://arxiv.org/abs/2108.01073), [RePaint](https://arxiv.org/abs/2201.09865) | invert real faces to noise, inpaint, sketch → face | varies | none |

Still training: `guidance/` (classifier-free guidance with CelebA's attribute labels) and `latent_diffusion/` (diffusion on a small autoencoder's latents, like Stable Diffusion).

## some figures

<table>
<tr>
<td width="50%"><img src="ddpm/figures/denoising.png"><br><sub><b>DDPM</b>: three faces being generated, with the network's guess of the final face under each step.</sub></td>
<td width="50%"><img src="ddim/figures/steps.png"><br><sub><b>DDIM</b>: same noise, 10 to 1000 steps. Without randomness the face stays the same, and 20 steps look like 1000.</sub></td>
</tr>
<tr>
<td><img src="flow_matching/figures/trajectories.png"><br><sub><b>Flow matching</b> on 2D points: curved DDIM paths vs nearly straight flow paths.</sub></td>
<td><img src="flow_matching/figures/steps.png"><br><sub><b>Flow matching vs DDIM</b> on faces: at 5 steps flow matching is already clean.</sub></td>
</tr>
<tr>
<td><img src="consistency/figures/steps.png"><br><sub><b>Consistency</b>: a face in one network call, a soft copy of what 20 DDIM steps make.</sub></td>
<td><img src="editing/figures/sdedit.png"><br><sub><b>SDEdit</b>: a rough input, noised part of the way and denoised back into a face.</sub></td>
</tr>
</table>

## run it

```bash
uv run python -m shared.data            # downloads CelebA once (1.4 GB)
uv run python -m ddpm.train             # ~12 h, draws ddpm/figures/ at the end
uv run python -m ddim.figures           # a couple of minutes, uses the trained DDPM
uv run python -m flow_matching.train    # ~12 h
uv run python -m consistency.train      # ~8 h, distils the trained DDPM
uv run python -m editing.figures        # no training, uses the trained DDPM
```

Works on Apple silicon, CUDA or CPU. Checkpoints go to `runs/` (not committed).

## things I learned

- The loss is useless for judging progress: DDPM's goes flat after ~10k iterations while the samples keep improving until 80k. Look at the samples.
- Seed bugs are sneaky. Drawing the fixed sample grid reset the training RNG, so every 2000 iterations reused the same batches (the sawtooth in [`loss.png`](ddpm/figures/loss.png)). Fixed, but the committed DDPM is from that run.
- From the same starting noise, separately trained DDPM and flow matching models make nearly the same face. The noise decides most of it.
- PyTorch on `mps` is slow for convs; bf16 autocast was the only speedup that helped (~1.4×).

Code is MIT. CelebA is for non-commercial research only and isn't included here.
