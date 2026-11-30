# diffusion-playground

I'm learning diffusion models by implementing the papers in the order they came out, in plain PyTorch, on 64×64 CelebA faces, on my MacBook. Each folder is one paper: the method in one short file, a training loop if it needs one, and a README that explains it through its figures.

![samples](ddpm/figures/samples.png)

Faces from pure noise. That's a 9M-parameter DDPM after 80k iterations, about 12 hours on an M5 Pro.

## steps

- [x] [`ddpm/`](ddpm/): add noise 1000 times, train a network to predict it, generate by removing it 1000 times. ([Ho et al., 2020](https://arxiv.org/abs/2006.11239))
- [x] [`ddim/`](ddim/): the same network, sampled without the random part of each step, so it can skip steps. 50 steps instead of 1000. ([Song et al., 2020](https://arxiv.org/abs/2010.02502))
- [x] [`flow_matching/`](flow_matching/): train the network to go from noise to image in a straight line. ([Lipman et al., 2022](https://arxiv.org/abs/2210.02747); [Liu et al., 2022](https://arxiv.org/abs/2209.03003))
- [x] [`consistency/`](consistency/): distil the DDPM into a model that does it in one step. ([Song et al., 2023](https://arxiv.org/abs/2303.01469))

Then, using the same CelebA faces, from quickest to build to longest:

- [x] [`editing/`](editing/): no training. Run DDIM backwards to turn a real face into its noise, then edit it: fill in a masked region, or turn a rough sketch into a face. ([SDEdit, Meng et al., 2021](https://arxiv.org/abs/2108.01073); [RePaint, Lugmayr et al., 2022](https://arxiv.org/abs/2201.09865))
- [ ] `guidance/`: train with CelebA's attribute labels (smiling, glasses, blond, …), then ask for them and turn the strength up. How text-to-image control works, with labels in place of text. ([Ho & Salimans, 2022](https://arxiv.org/abs/2207.12598))
- [ ] `latent_diffusion/`: train a small autoencoder that compresses faces, then run diffusion on the compressed version. How Stable Diffusion works. ([Rombach et al., 2021](https://arxiv.org/abs/2112.10752))

## ddpm

![denoising](ddpm/figures/denoising.png)

Three faces being generated. The noisy rows are what the sampler actually holds; the rows under them are the network's guess of the final face at that point. A blurry average face shows up around step 700, and the last few hundred steps only add detail.

## ddim

![steps](ddim/figures/steps.png)

The same three starting noises at 10 to 1000 steps. With DDPM-style sampling (`eta = 1`) you get a different face every time. With DDIM (`eta = 0`) you get the same face at every step count, and 20 steps already looks like 1000: 0.6 s instead of 12.3 s for these three. No retraining; it's the same network.

## flow matching

![steps](flow_matching/figures/steps.png)

DDIM on the DDPM vs flow matching, from the same noise. The straight path pays off at few steps: at 5 steps flow matching already gives a clean face, DDIM a grainy one. And two separately trained networks turn the same noise into nearly the same face.

## consistency

![steps](consistency/figures/steps.png)

The DDPM distilled into a model that jumps from noise to a face in one network call. One step gives a soft copy of what 20 DDIM steps would make; DDIM itself gives noise at 1 or 2 steps.

## run it

```bash
uv run python -m shared.data     # downloads CelebA once (1.4 GB) -> data/celeba64.npy
uv run python -m ddpm.train      # ~12 h on an M5 Pro, draws ddpm/figures/ at the end
uv run python -m ddim.figures    # a couple of minutes, uses the trained DDPM
uv run python -m flow_matching.train   # ~12 h
uv run python -m consistency.train     # ~8 h, distils the trained DDPM
uv run python -m editing.figures       # no training, uses the trained DDPM
```

Works on Apple silicon, CUDA or CPU. Checkpoints go to `runs/` (not committed).

## notes

- The DDPM loss goes flat after ~10k iterations while the samples keep improving until 80k. Judge by the samples.
- The training loop had a seeding bug: drawing the fixed sample grid also reset the training RNG, so every 2000 iterations reused the same batches (the sawtooth in [`loss.png`](ddpm/figures/loss.png)). Fixed, but I didn't retrain; the committed model is from that run.
- PyTorch on `mps` is slow for convs; bf16 autocast was the only speedup that helped (~1.4×).

CelebA is for non-commercial research only and isn't included here.
