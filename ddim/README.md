# DDIM

Song, Meng & Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2020.

DDPM makes good faces but needs 1000 network calls for each one. DDIM gets the same quality in about 50, **without training anything new**: it uses the [DDPM](../ddpm/) network exactly as it is.

## The idea

At every step, the DDPM network predicts the noise in `x_t`. From that, DDPM computes a slightly cleaner image and then **adds fresh random noise** before the next step. That random part is why it works best with tiny steps: with big steps the fresh noise can't be cleaned up in time, so faces come out softer.

DDIM looks at the same prediction differently. The noise prediction also gives a guess of the clean face `x0` (the "guess" row in DDPM's `denoising.png`). So to get to an earlier step, just mix that guess with the predicted noise in the amounts that step should have:

```
x_prev = sqrt(alpha_bar_prev) * guess_of_x0  +  sqrt(1 - alpha_bar_prev) * predicted_noise
```

Nothing random is added. Two things follow:

- **Big jumps work.** The mix is valid for any earlier step, so you can go 999 → 978 → 958 … instead of 999 → 998 → 997 ….
- **The starting noise decides the face.** The same noise always gives the same face, at any number of steps. The noise becomes a code for the face.

A knob `eta` brings the randomness back: `eta = 0` is DDIM, `eta = 1` behaves like DDPM.

**The full step (Eq. 12)** builds the image for the previous step out of three parts:

```
x_prev = sqrt(alpha_bar_prev) * guess_of_x0                      # the face, scaled for that step
       + sqrt(1 - alpha_bar_prev - sigma**2) * predicted_noise   # the noise it already has
       + sigma * fresh_random_noise                              # new noise
```

and `eta` sets how much new noise goes in (Eq. 16):

```
sigma = eta * sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * sqrt(1 - alpha_bar_t / alpha_bar_prev)
```

- `x_t` is the current image, at step `t`. `x_prev` is the image at the next step we visit, which can be 20 or more steps earlier.
- `alpha_bar_t` and `alpha_bar_prev` are DDPM's schedule at those two steps: how much of the face survives there. After the last step `alpha_bar_prev = 1`, a clean image.
- `predicted_noise` is the network's output `eps_theta(x_t, t)`, exactly as in DDPM.
- `guess_of_x0 = (x_t - sqrt(1 - alpha_bar_t) * predicted_noise) / sqrt(alpha_bar_t)`, DDPM's Eq. 4 solved for `x0`.
- `fresh_random_noise` is new Gaussian noise; `sigma` is how much of it goes in.
- `eta` scales `sigma`: 0 adds none, 1 adds about as much as DDPM.

With `eta = 0`, `sigma = 0` and the full step is the two-part mix above. The paper writes `alpha_t` for what DDPM calls `alpha_bar_t`; this repo keeps DDPM's names.

## How it differs from DDPM

Both take one step the same way: predict the noise, turn it into a guess of `x0`, then build the image for the previous step out of the three parts of Eq. 12 above. The only difference is `sigma`, how much *new* noise goes in:

- **DDPM:** `sigma` is about `sqrt(beta_t)`, so a little fresh noise is added at every step. Each step can only clean up a little of it, so it is meant to run all 1000 steps; with fewer, faces get softer (the `eta = 1` rows in `steps.png`). ([`ddpm.py`](../ddpm/ddpm.py) writes its step in a different form: it is Eq. 12 with `eta = 1`, except that its new noise is `sqrt(beta_t)`, a little larger than Eq. 16's `sigma`.)
- **DDIM:** `sigma = 0`. The image is built only from the guess and the noise it already has, so a step to any earlier step lands where it should, even 20 or 100 steps back.

| | DDPM | DDIM |
|---|---|---|
| Training | Algorithm 1 | none: same network, same weights |
| New noise per step | yes | no (`eta = 0`) |
| Steps to make a face | 1000, one at a time | any number, e.g. 50, by skipping |
| Same starting noise twice | two different faces | the same face, at any step count |
| Time for 3 faces here (M5 Pro) | 12.3 s (1000 network calls) | 0.6 s (50 steps) |

So DDIM is not a new model. It is a faster, deterministic way to sample from the DDPM model.

## The code

[`ddim.py`](ddim.py) is the whole method, one sampling function:

| Paper | Code | What it does |
|---|---|---|
| Section 4.2 | `timesteps` | which steps to visit, e.g. 50 evenly spaced out of 1000 |
| Eq. 12 | `sample` | guess `x0` (DDPM's `predict_x0`), then jump to the previous visited step |
| Eq. 16 | `sigma` in `sample` | how much randomness to add back (`eta`) |

There is no `train.py`. [`figures.py`](figures.py) loads the trained DDPM and draws the figures:

```bash
uv run python -m ddim.figures    # needs runs/ddpm/model.pt from ddpm/
```

## What to look at

**Fewer steps.** Three starting noises, each sampled at 10 to 1000 steps (time for all three above each column). In the `eta = 0` rows the face is the same at every step count, and 20 steps already looks like 1000; at 10 steps the first face has a smudge in its hair. In the `eta = 1` rows new randomness is added at each step, so every column is a different face, and with few steps they come out softer.

![steps](figures/steps.png)

**The noise is a code for the face.** Take two starting noises and walk between them; DDIM (50 steps) turns each point into a face. The faces change smoothly: hair, lighting and expression slide from one to the other. With DDPM this wouldn't work, because the randomness added along the way would give an unrelated face at each point.

![interpolation](figures/interpolation.png)

The walk is along a sphere (`slerp` in [`figures.py`](figures.py)), not a straight line: random noise of this size always sits near a sphere, and the straight midpoint between two noises would be too small to look like noise.

## Simplifications and limits

**Same as the paper.**

- Eq. 12 for the step and Eq. 16 for `sigma`, with the `eta` knob.
- Visiting an evenly spaced subset of the 1000 steps (the paper's "linear" choice of steps), rounded down to whole steps.
- Sampling from a network trained only with DDPM's loss, without retraining. That is the paper's main point.

**Different or left out.**

- The guess of `x0` is not clipped to [-1, 1] before it is used. The paper's equations don't clip either; many implementations do.
- `eta = 1` uses Eq. 16's `sigma`, not DDPM's `sigma^2 = beta_t`. So it is *like* DDPM, not identical to `ddpm.sample`.
- Only the linear spacing of steps. For CIFAR-10 the paper also uses a quadratic spacing that visits more of the small, late steps.

**Where it falls short.**

- 1 or 2 steps fail: you get a blob of colour, not a face (see the DDIM rows of [flow matching's `steps.png`](../flow_matching/figures/steps.png)). With so few steps almost everything rests on the guess of `x0` at `t = 999`, which is still mostly noise (first "guess" column in DDPM's `denoising.png`).
- At 10 steps faces are softer and can have small smudges.
- It inherits every limit of the [DDPM](../ddpm/) model: 9M parameters, 64x64, 80k iterations, judged by eye, trained in the run with the seeding bug.

**Next:** [flow matching](../flow_matching/) changes the training itself, so the paths from noise to face are straight.
