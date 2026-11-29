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
uv run python -m ddpm.train      # 80k iterations, ~12 hours on an M5 Pro
uv run python -m ddpm.figures
```

## What to look at

All of these come from the model after 80,000 iterations (~12 hours on an M5 Pro).

**What the network actually predicts.** Each column is the same face at a different noise level. The network only outputs the noise (third row), and it looks almost identical to the real noise (second row). But subtract it and you get the guess of the clean face (last row): sharp at `t = 50`, a blurry "average face" at `t = 750`, nothing useful at `t = 950`.

![what the network sees](figures/what_the_network_sees.png)

**Where the network is wrong.** The opposite of what you might expect: the error is largest at small `t`. With almost no noise, telling the noise apart from fine detail like skin and hair is hard. With almost only noise, the noise is nearly the whole image, so predicting it is easy. (A wrong guess at small `t` matters less, because there the noise is tiny.)

![error per step](figures/error_per_step.png)

**Generating a face.** Every other row is `x_t`, the image being generated; the row under it is the network's guess of where it is heading. The rough layout of a face appears by `t ≈ 700`, hair and background are settled by `t ≈ 400`, and the last few hundred steps only add detail. The guess changes its mind along the way: the first face starts out as a man at `t = 500`.

![denoising](figures/denoising.png)

**Training.** The same eight starting noises, sampled every few thousand iterations. Early models give washed-out colour. Some faces settle by 18k; the bald man and the pale face in the middle only appear between 34k and 48k, which is why this run went on to 80k. A few still look odd at the end.

![training](figures/training.png)

**Samples** after 80k iterations. Most are convincing; a few are washed out or distorted.

![samples](figures/samples.png)

**The loss stops telling you much.** It drops fast in the first few thousand iterations, then looks flat:

![loss](figures/loss.png)

It is still falling, just slowly (mean per 10k iterations: 0.023 → 0.019 → 0.017 → 0.016). Two reasons it looks flat:

- Most of the loss can never go away. At small `t` there is so little noise that it can't be told apart from fine detail in the face, so the error there has a floor (see the figure above).
- Sampling runs the network 1000 times in a row, so a noise guess that is slightly better adds up to a clearly better face.

So judge a diffusion model by its samples, not its loss curve: between 40k and 80k iterations the loss barely moves, but the faces get visibly better.

The sawtooth that repeats every 2000 iterations is a bug, kept here because these figures come from that run: `train.py` reset the random seed to draw the same sample grid each time, and that also reset the batches, so training saw the same 2000 batches over and over. It is fixed now (`torch.manual_seed(it)` after drawing the grid); a new run gives a plain noisy curve.

**Next:** [DDIM](../ddim/) samples from this same network in 50 steps instead of 1000, without training anything new.
