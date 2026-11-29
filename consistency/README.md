# Consistency models

Song, Dhariwal, Chen & Sutskever, [Consistency Models](https://arxiv.org/abs/2303.01469), 2023.

[DDIM](../ddim/) makes a face from the [DDPM](../ddpm/) network in about 20 steps, but 1 or 2 steps give a blob of colour. A consistency model makes a face in **one** network call. Here it is not trained from scratch: it is **distilled** from the DDPM network, which acts as a teacher.

## The idea

With DDIM (`eta = 0`) nothing random happens after the start, so every starting noise follows one fixed path down to one face. DDIM walks that path in 20 small steps. A consistency model learns a function `f` that jumps from **any** point on a path straight to its end:

```
f(x_t, t) = f(x_s, s)     for any two points x_t, x_s on the same path   (the consistency property)
f(x, 0)   = x             a point already at the end stays put          (the boundary condition)
```

- `x_t` is a noisy image at DDPM step `t` (0 to 999), like everywhere in this repo.
- The end of a path is its point at step `t = 0`, which is a face (with noise of size 0.01 left in it).

Together the two lines say: `f` gives the end of the path, from wherever you are on it. So `f(noise, 999)` is a face in one call.

**How it is trained (Algorithm 2).** Nobody knows the end of a path without walking it. But you don't need to: it is enough that **neighbouring** points on a path give the same answer. Take a training face, noise it to step `t_{n+1}`, let the teacher take one DDIM step to the neighbouring step `t_n`, and ask that `f` gives the same answer at both points:

```
x_next = sqrt(alpha_bar[t_{n+1}]) * x0 + sqrt(1 - alpha_bar[t_{n+1}]) * noise   # a training face, noised
x_hat  = ddim_step(teacher, x_next, from t_{n+1} to t_n)                        # one step along its path
loss   = d( f_student(x_next, t_{n+1}),  f_target(x_hat, t_n) )
```

- `t_1 < ... < t_N` are `N = 20` evenly spaced steps: 0, 52, 105, ..., 946, 999, the same ones DDIM visits with 20 steps.
- `teacher` is the trained DDPM network, frozen. `ddim_step` is DDIM's Eq. 12 with `eta = 0`, one step of the teacher's path.
- `f_student` is the network being trained. It starts as a copy of the teacher.
- `f_target` is a slow copy of the student (below). Its answer is treated as a fixed target: no gradient flows through it.
- `d` measures how far apart the two answers are (below).

Why this works: at `t_1 = 0` the boundary condition makes `f` exact for free. Training makes `f` at `t_2` agree with `f` at `t_1`, so `f` at `t_2` is right; then `t_3` agrees with `t_2`, and so on up to 999. The right answer spreads up the path one link at a time, all links at once.

**The slow copy.** After every training step:

```
target = 0.95 * target + 0.05 * student     # mu = 0.95 in the paper
```

so the student is not chasing a target that moves with each of its own steps.

**The distance.** The Pseudo-Huber distance, from Song & Dhariwal, [Improved Techniques for Training Consistency Models](https://arxiv.org/abs/2310.14189), 2023:

```
d(a, b) = sqrt(|a - b|^2 + c^2) - c,     c = 0.00054 * sqrt(3 * 64 * 64) = 0.06
```

`|a - b|^2` is the sum of squared pixel differences over the whole image. For small differences this behaves like the squared distance, for big ones like the plain distance, so a few bad pairs don't dominate the batch. The original paper's best results used LPIPS, a distance measured by another trained network; this needs none.

**What f looks like.** `f` is the network plus a fixed wrapper that makes the boundary condition true no matter what the network outputs (Eq. 5):

```
f(x, t) = c_skip(t) * x + c_out(t) * guess_of_x0(x, t)

c_skip(t) = 0.25 / ((10 t)^2 + 0.25)          1 at t = 0, about 0 from t = 1 on
c_out(t)  = 10 t / sqrt((10 t)^2 + 0.25)       0 at t = 0, about 1 from t = 1 on
```

- `guess_of_x0 = (x_t - sqrt(1 - alpha_bar_t) * predicted_noise) / sqrt(alpha_bar_t)`, DDPM's guess of the clean face, from the network's noise prediction.
- At `t = 0`, `f(x, 0) = 1 * x + 0 * guess = x`: the boundary condition, exactly.
- At every other grid step, `f` is the network's guess of `x0`. So before any training the student is "DDIM in one step": it jumps from `x_t` to its current guess of `x0`. Training changes the network until that guess is the end of the path instead of a blur.

**Sampling (Algorithm 1).** One step is `x = f(noise, 999)`. For more steps, add noise back and jump again:

```
x = f(noise, 999)
for s in (499,):                              # or (749, 499, 249) for 4 steps
    x = sqrt(alpha_bar_s / alpha_bar_0) * x + sqrt(1 - alpha_bar_s / alpha_bar_0) * fresh_noise
    x = f(x, s)
```

The re-noising is DDPM's forward process from step 0 (where `x` is) to step `s`. Each round can repair some of what the last jump got wrong, at the cost of one more network call.

## How it differs from DDIM and flow matching

| | DDIM | flow matching | consistency model |
|---|---|---|---|
| Training | none, reuses DDPM | from scratch, new loss | fine-tunes DDPM with a teacher (distillation) |
| The network learns | the noise in `x_t` | the direction along a straight path | where the path **ends** |
| Network calls per face | ~20 | ~10 to 50 | 1 (or 2 to 4) |
| Needs | DDPM | data | DDPM + data |

DDIM and flow matching both learn a local direction and follow it in many small steps. The consistency model learns the whole trip at once. The price: it can at best match what the teacher's 20 DDIM steps would make, because that is what it is taught.

## The code

[`consistency.py`](consistency.py) is the method, [`train.py`](train.py) the training loop:

| Paper | Code | What it does |
|---|---|---|
| Section 4, time grid | `N`, `TS` | the 20 steps `t_1 = 0 < ... < t_20 = 999`, DDIM's |
| Eq. 5, Appendix C | `coefficients`, `f` | the wrapper `c_skip * x + c_out * guess_of_x0`, exact at `t = 0` |
| Algorithm 2, `Phi` | `ddim_step` | one teacher step along the path (DDIM Eq. 12, `eta = 0`) |
| Algorithm 2, `d` | `pseudo_huber` | the distance, from the improved-techniques paper |
| Algorithm 2 | `loss` | noise to `t_{n+1}`, teacher step to `t_n`, compare `f` at both |
| Algorithm 2, `theta^-` | `target` in `train.py` | the slow copy, `mu = 0.95` |
| Algorithm 1 | `sample` | one jump, or jump / re-noise / jump |

```bash
uv run python -m consistency.train                  # 40k iterations, needs runs/ddpm/model.pt, writes to runs/consistency/
uv run python -m consistency.train --resume         # continue after stopping
uv run python -m consistency.train --fake --iters 4 # check the code runs, on random images
uv run python -m consistency.figures                # redraw the figures
```

## What to look at

**Points in 2D first.** Faces have too many numbers to draw, so here the same method runs on points from 8 blobs (as in [flow matching](../flow_matching/)'s `trajectories.png`). A tiny network is trained with DDPM's loss, then distilled with the exact `consistency.loss` that `train.py` uses. All four panels start from the same 500 noise points; the title gives the average distance from a sample to its nearest blob (points from the data itself: about 0.06).

![toy](figures/toy.png)

- **DDIM, 1 step** fails completely: every point lands on the edge of the square. At step 999 the guess of `x0` divides the noise prediction's small error by `sqrt(alpha_bar_999) = 0.006`, so it shoots far out and gets clipped to [-1, 1].
- **DDIM, 20 steps** is what the student is taught: points on the ring of blobs, with some between the blobs.
- **Consistency model, 1 step** has learned to aim at the blobs: half the distance of DDIM's 1 step, and many points sit in the blobs. But it is still far noisier than the 20 DDIM steps it imitates.
- **2 steps** helps a little.

The scatter in the consistency panels comes from the same division by 0.006: to put a point within 0.05 of where it should go, the network has to get its noise prediction right to about 0.0003. That is hard for a small network (see the limits below).

<!-- Face figures, once runs/consistency/model.pt exists (uv run python -m consistency.figures):
steps.png: three starting noises; rows DDIM and consistency, columns 1, 2, 4 steps and DDIM 20 steps (the teacher's answer).
samples.png: 32 faces, one network call each.
Describe what is actually visible. -->

## Simplifications and limits

**Same as the paper.**

- Consistency distillation (Algorithm 2) with a frozen teacher, a student that starts from the teacher's weights, and a slow target copy (`mu = 0.95`, the paper's CD setting for ImageNet 64 and LSUN; for CIFAR-10 it used 0).
- The wrapper of Eq. 5, so that `f(x, 0) = x` holds exactly.
- Equal weight for every step pair (`lambda(t_n) = 1`) and no dropout, as in the paper's CD runs.
- Multistep sampling of Algorithm 1.

**Different, and why.**

- **DDPM's steps instead of noise levels.** The paper works with `x = x0 + sigma * noise` and `sigma` from 0.002 to 80. Here everything stays on DDPM's 1000 steps, so the teacher can be used as it is. The grid is DDIM's 20 evenly spaced steps; the paper used 18 points (CIFAR-10) or 40, spaced by noise level.
- **The teacher's step is DDIM**, which is a simple one-step (Euler-like) solver of the teacher's path. The paper's best CD results used Heun's solver, which costs two teacher calls per step.
- **`f` wraps DDPM's guess of `x0`**, not a raw network output, and `c_skip`, `c_out` use the step number (`10 t`) instead of the noise level. Both come from [Latent Consistency Models](https://arxiv.org/abs/2310.04378) (Luo et al. 2023), which distil a noise-predicting model like this one. With the paper's own `c_skip` on DDPM's noise level, the untrained student would keep 89% of `x_t` at step 52, noise included, instead of using the teacher's good guess there.
- **Pseudo-Huber instead of LPIPS**, from the improved-techniques paper; no extra network needed.
- **Float32 for the student.** The other steps in this repo train in bf16. Here the student and its target run in float32 and only the teacher in bf16: bf16 rounds the noise prediction by about 0.002, and the guess of `x0` at step 999 multiplies that into about 0.36 per pixel. It makes training about 1.5x slower.
- **Much smaller budget:** 40k iterations of batch 64, learning rate 2e-5, against the paper's 600k to 800k iterations of batch 512 to 2048.
- **Sampling times are evenly spaced** (999, 499 for 2 steps). The paper searched for the best ones.

**Where it falls short.**

- It can at best be as good as 20-step DDIM on the same DDPM model, and inherits all of that model's limits.
- Predicting noise is a poor fit for one big jump: at step 999 a tiny error in the noise becomes a big error in the face (the toy figure). The paper's networks output the face more directly. On the toy data, letting the network output `x0` directly lands one-step samples at 0.12 from the blobs instead of 0.23 (both after 12,000 distillation steps, three times the figure's), but then the student no longer starts as DDIM.

**Next:** [editing](../editing/) (coming).
