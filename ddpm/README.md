# DDPM

Ho, Jain & Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020.

The paper that made diffusion work. Everything after it builds on these few ideas.

## The idea

**Destroying an image is easy.** Add a little Gaussian noise, then a little more, 1000 times. At the end nothing of the face is left: it is pure noise.

![forward](figures/forward.png)

How much noise gets added at each step is the *schedule*. `alpha_bar` tracks how much of the original image survives:

![schedule](figures/schedule.png)

**Undoing it is what the network learns.** Show it a noisy face and the step number `t`, and ask: *which noise was added?* If it can answer that, subtracting the noise gives back a slightly cleaner image.

**Generating is undoing, starting from nothing.** Begin with pure noise, which looks just like step 1000 of any face, and remove the predicted noise one step at a time. After 1000 steps you have a face that was never in the dataset.

## The code

[`ddpm.py`](ddpm.py) follows the paper line by line:

| Paper | Code | What it does |
|---|---|---|
| Section 4 | `betas`, `alphas`, `alpha_bars` | the schedule: 1000 steps, noise from 0.0001 to 0.02 |
| Eq. 4 | `add_noise` | jump straight to any step `t` in one go |
| Algorithm 1 | `loss` | random face, random `t`, predict the noise, mean squared error |
| Algorithm 2 | `sample` | 1000 steps from noise to face |

[`train.py`](train.py) is the training loop. [`figures.py`](figures.py) draws everything on this page. The network is a small UNet ([`shared/unet.py`](../shared/unet.py)); its details don't matter for the idea.

```bash
uv run python -m ddpm.train      # ~5.5 hours on an M5 Pro
uv run python -m ddpm.figures
```

## What to look at

<!-- figures that need the trained model are added here once it is trained:
     what_the_network_sees.png, error_per_step.png, denoising.png, training.png, samples.png, loss.png -->
