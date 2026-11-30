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
f(x, t) = c_skip(t) * x + c_out(t) * network(x, t)

c_skip(t) = 0.25 / ((10 t)^2 + 0.25)          1 at t = 0, about 0 from t = 1 on
c_out(t)  = 10 t / sqrt((10 t)^2 + 0.25)       0 at t = 0, about 1 from t = 1 on
```

- `network(x, t)` is the UNet's output, read directly as the clean face (the end of the path).
- At `t = 0`, `f(x, 0) = 1 * x + 0 * network = x`: the boundary condition, exactly.
- At every other grid step, `f` is just the network's output.

**Why the network outputs the face, not the noise.** The student starts from the DDPM weights, which predict noise. The obvious alternative, used by [Latent Consistency Models](https://arxiv.org/abs/2310.04378), keeps that meaning and uses DDPM's guess of the face instead:

```
guess_of_x0 = (x_t - sqrt(1 - alpha_bar_t) * predicted_noise) / sqrt(alpha_bar_t)
```

Then the untrained student is exactly "DDIM in one step", a nice place to start. But at `t = 999`, `sqrt(alpha_bar_t) = 0.006`: every error in the predicted noise ends up 157 times bigger in the face, and the one-step sample is made exactly there. On the 2D toy data below, that version landed one-step samples 0.29 from the data (0.23 after three times the training); the direct output lands them at 0.14. (bf16 makes it worse still: its rounding alone would blur the guess by 0.36 per pixel at `t = 999`.) The paper's own networks output the face directly too.

The price: the DDPM weights output noise, but the student's output is read as a face. So the student does **not** start as one-step DDIM; it first has to relearn what its output means. The weights still give it a head start: everything the network knows about faces and noise is in there.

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
| Eq. 5, Appendix C | `coefficients`, `f` | the wrapper `c_skip * x + c_out * network`, exact at `t = 0` |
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

**Points in 2D first.** Faces have too many numbers to draw, so here the same method runs on points from 8 blobs (as in [flow matching](../flow_matching/)'s `trajectories.png`). A tiny network is trained with DDPM's loss, then distilled with the exact `consistency.loss` that `train.py` uses. All four panels start from the same 500 noise points; the title gives the average distance from a sample to its nearest blob (points from the data itself: about 0.06). Distilling takes 4,000 steps, under a minute on the CPU.

![toy](figures/toy.png)

- **DDIM, 1 step** fails completely: every point lands on the edge of the square. At step 999 the guess of `x0` divides the noise prediction's small error by `sqrt(alpha_bar_999) = 0.006`, so it shoots far out and gets clipped to [-1, 1].
- **DDIM, 20 steps** is what the student is taught: points on the ring of blobs, with some between the blobs.
- **Consistency model, 1 step** lands on the same ring as the 20 DDIM steps, in one network call: 0.14 from the blobs against the teacher's 0.11. A few points stray inside the ring.
- **2 steps** is not better here (0.16): re-noising back to step 499 and jumping again spreads the points a little. The paper picks the intermediate time by search; 499 is just the even split.

**Faces, in few steps** (`steps.png`). The same three noises as in DDIM's and flow matching's figures: DDIM on the DDPM, and the consistency model, at 1, 2 and 4 network calls, then DDIM at 20 steps (what the student was taught to land on).

![steps](figures/steps.png)

- At 1 and 2 steps DDIM gives coloured noise; the consistency model gives a face. Flow matching at 1 step gave a blurry average face; this one has hair, eyes and a background.
- The 1-step face is a rough copy of the teacher's 20-step answer: the same woman with dark hair, the same man in profile against blue. Blurrier and with smeared details, but the right face.
- The bottom pair misses: the teacher's bald man with glasses comes out as a man with grey hair and a hint of glasses.
- More steps do not make the same face sharper. Each extra step adds fresh noise and jumps again, so by 4 steps the face has drifted into a different person. With this little training, 1 step is the one to look at.

**32 faces, one network call each** (`samples.png`).

![samples](figures/samples.png)

Clearly faces, with expressions, hair and lighting, but soft and smudged next to DDPM's 1000 steps: about what 40k iterations, instead of the paper's 600k+, can buy.


## Simplifications and limits

**Same as the paper.**

- Consistency distillation (Algorithm 2) with a frozen teacher, a student that starts from the teacher's weights, and a slow target copy (`mu = 0.95`, the paper's CD setting for ImageNet 64 and LSUN; for CIFAR-10 it used 0).
- The wrapper of Eq. 5, so that `f(x, 0) = x` holds exactly.
- Equal weight for every step pair (`lambda(t_n) = 1`) and no dropout, as in the paper's CD runs.
- Multistep sampling of Algorithm 1.

**Different, and why.**

- **DDPM's steps instead of noise levels.** The paper works with `x = x0 + sigma * noise` and `sigma` from 0.002 to 80. Here everything stays on DDPM's 1000 steps, so the teacher can be used as it is. The grid is DDIM's 20 evenly spaced steps; the paper used 18 points (CIFAR-10) or 40, spaced by noise level.
- **The teacher's step is DDIM**, which is a simple one-step (Euler-like) solver of the teacher's path. The paper's best CD results used Heun's solver, which costs two teacher calls per step.
- **`c_skip`, `c_out` use the step number** (`10 t`) instead of the noise level, as in [Latent Consistency Models](https://arxiv.org/abs/2310.04378). The paper's formula on DDPM's noise level would still give `c_skip = 0.89` at step 52, so `f` there would be mostly the noisy `x_t` itself, and the network would have little say.
- **The student starts from the teacher's weights but with a new meaning for its output** (the face instead of the noise), so it first relearns what to output. The paper's students start from a teacher that already outputs (a scaled) face.
- **Pseudo-Huber instead of LPIPS**, from the improved-techniques paper; no extra network needed.
- **Much smaller budget:** 40k iterations of batch 64, learning rate 4e-5, against the paper's 600k to 800k iterations of batch 512 to 2048. Each iteration runs three networks (teacher, target, student), so it is about 0.7x as fast as a DDPM iteration: roughly 1.3 iterations per second, about 8 hours for 40k on an M5 Pro.
- **Sampling times are evenly spaced** (999, 499 for 2 steps). The paper searched for the best ones.

**Where it falls short.**

- It can at best be as good as 20-step DDIM on the same DDPM model, and inherits all of that model's limits.
- One-step faces are soft and smudged, and extra steps drift to a different face instead of sharpening it.
- The first part of training goes into relearning what the output means, not into consistency. With only 40k iterations that is a real cost.

**Next:** [editing](../editing/).
