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

**The equations.** One step of noise (Eq. 2):

```
x_t = sqrt(1 - beta_t) * x_{t-1} + sqrt(beta_t) * eps        # i.e. q(x_t | x_{t-1})
```

- `x_0` is the clean face (pixels scaled to [-1, 1]), `x_t` the face after `t` steps of noise, `x_T` with `T = 1000` is pure noise.
- `eps` is fresh Gaussian noise: same shape as the image, mean 0, variance 1.
- `beta_t` is how much new noise step `t` mixes in: 0.0001 at the start, rising to 0.02 (left plot above).

Many small Gaussian steps add up to one Gaussian, so you can jump to any step at once (Eq. 4):

```
alpha_t     = 1 - beta_t
alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
```

- `alpha_t` is how much of the image one step keeps.
- `alpha_bar_t` is how much of the original survives all `t` steps (its square root is the solid curve in the right plot above): near 1 at the start, near 0 at the end.

Training (Algorithm 1): take a real face `x_0`, a random step `t` and random noise `eps`, make `x_t` with Eq. 4, and minimise

```
loss = || eps - eps_theta(x_t, t) ||^2
```

- `eps_theta` is the network (`theta` are its weights). It sees the noisy image and the step, and guesses the noise.

Predicting the noise is enough. Put the guess into Eq. 4 and solve for `x_0`, and you get a guess of the clean face:

```
guess_of_x0 = (x_t - sqrt(1 - alpha_bar_t) * eps_theta(x_t, t)) / sqrt(alpha_bar_t)
```

The same guess also tells you which way to step. Sampling (Algorithm 2) starts from `x_T` = pure noise and repeats, for `t = T` down to 1:

```
x_{t-1} = 1 / sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta(x_t, t)) + sigma_t * z
sigma_t^2 = beta_t
```

- The first part removes a bit of the predicted noise and rescales.
- `z` is fresh Gaussian noise, and `sigma_t` how much of it goes back in. On the last step `z = 0`.

The paper counts steps 1 to 1000; the code counts 0 to 999.

## The problem it solved

Before DDPM the two main ways to generate images were GANs and VAEs. GANs gave sharp images, but training was a fragile balance between two networks and they often covered only part of the data (missing variety). VAEs trained stably but gave blurry images. DDPM got both: a plain regression loss that trains stably, and sharp, varied samples. The trick is to split generation into many small denoising steps, each one easy to learn.

## The code

[`ddpm.py`](ddpm.py) follows the paper line by line:

| Paper | Code | What it does |
|---|---|---|
| Section 4 | `betas`, `alphas`, `alpha_bars` | the schedule: 1000 steps, noise from 0.0001 to 0.02 |
| Eq. 4 | `add_noise` | jump straight to any step `t` in one go |
| Algorithm 1 | `loss` | random face, random `t`, predict the noise, mean squared error |
| Eq. 4, solved for `x_0` | `predict_x0` | the guess of the clean face from the predicted noise |
| Algorithm 2 | `sample` | 1000 steps from noise to face, with `sigma_t^2 = beta_t` |

[`train.py`](train.py) is the training loop. [`figures.py`](figures.py) draws everything on this page. The network is a small UNet ([`shared/unet.py`](../shared/unet.py), following the paper's Appendix B); its details don't matter for the idea.

```bash
uv run python -m ddpm.train      # 80k iterations, ~12 hours on an M5 Pro
uv run python -m ddpm.figures
```

## What to look at

All of these come from the model after 80,000 iterations (~12 hours on an M5 Pro).

**What the network actually predicts.** Each column is the same face at a different noise level. The network only outputs the noise (third row), and it looks almost identical to the real noise (second row). But subtract it and you get the guess of the clean face (last row): sharp at `t = 50`, a blurry "average face" at `t = 750`, nothing useful at `t = 950`.

![what the network sees](figures/what_the_network_sees.png)

**Where the network is wrong.** The opposite of what you might expect: the error is largest at small `t`. With almost no noise, telling the noise apart from fine detail like skin and hair is hard. With almost only noise, the noise is nearly the whole image, so predicting it is easy. (A wrong guess at small `t` matters less, because there the noise is tiny.)

![error per step](figures/error_per_step.png)

**Generating a face.** Every other row is `x_t`, the image being generated; the row under it is the network's guess of where it is heading. The rough layout of a face appears by `t ≈ 700`, hair and background are settled by `t ≈ 300`, and the last few hundred steps only add detail. The guess changes its mind along the way: the first face starts out as a man at `t = 500`.

![denoising](figures/denoising.png)

**Training.** The same eight starting noises, sampled every few thousand iterations. Early models give washed-out colour. Some faces settle by 18k; the bald man and the pale face in the middle only appear between 34k and 48k, which is why this run went on to 80k. A few still look odd at the end.

![training](figures/training.png)

**Samples** after 80k iterations. Most are convincing; a few are washed out or distorted.

![samples](figures/samples.png)

**The loss stops telling you much.** It drops fast in the first few thousand iterations, then looks flat:

![loss](figures/loss.png)

It is still falling, just slowly (mean per 20k iterations: 0.021 → 0.018 → 0.017 → 0.016). Two reasons it looks flat:

- Most of the loss can never go away. At small `t` there is so little noise that it can't be told apart from fine detail in the face, so the error there has a floor (see the figure above).
- Sampling runs the network 1000 times in a row, so a noise guess that is slightly better adds up to a clearly better face.

So judge a diffusion model by its samples, not its loss curve: between 40k and 80k iterations the loss barely moves, but the faces get visibly better.

The sawtooth that repeats every 2000 iterations is a bug, kept here because these figures come from that run: `train.py` reset the random seed to draw the same sample grid each time, and that also reset the batches, so training saw the same 2000 batches over and over. It is fixed now: the grid's starting noise comes from its own `torch.Generator`, and nothing re-seeds the global random generator any more. A new run gives a plain noisy curve.

## Simplifications and limits

**Same as the paper.**

- `T = 1000` steps, linear `beta_t` from 0.0001 to 0.02.
- The noise-prediction loss of Algorithm 1 and the sampler of Algorithm 2 with `sigma_t^2 = beta_t`.
- A UNet with the same structure: ResBlocks with GroupNorm, self-attention at 16x16, a sinusoidal time embedding, dropout 0.1.
- Adam at 2e-4, gradient clipping at 1.0, random horizontal flips, and sampling from an EMA of the weights.

**Scaled down to fit one laptop.**

| | Paper | Here |
|---|---|---|
| Data | CIFAR-10 at 32x32, CelebA-HQ and LSUN at 256x256 | CelebA at 64x64 |
| Network | 35.7M parameters (CIFAR-10), 114M at 256x256 | 9M (64 base channels instead of 128) |
| Training | 800k iterations at batch 128 (CIFAR-10) | 80k iterations at batch 64, ~12 hours |
| EMA decay | 0.9999 | 0.9995: averages about the last 2,000 iterations instead of 10,000, which suits a run this short |
| Precision | float32 | bf16 autocast (~1.4x faster on Apple GPUs) |

**Where it falls short.**

- No FID or other score: the model is judged by eye. Don't compare it with the paper's numbers.
- A few samples still fail: washed out or distorted (see the samples above).
- Slow: 1000 network calls per face, about 12 seconds for three faces on the M5 Pro. DDIM fixes this.
- The committed model and `loss.png` come from the run with the seeding bug described above (batches repeating every 2000 iterations). `train.py` is fixed; the model was not retrained.

**Next:** [DDIM](../ddim/) samples from this same network in 50 steps instead of 1000, without training anything new.
