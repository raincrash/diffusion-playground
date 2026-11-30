# Flow matching

Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022, and Liu et al., [Flow Straight and Fast](https://arxiv.org/abs/2209.03003) (rectified flow), 2022.

[DDIM](../ddim/) made sampling faster without touching training. Flow matching changes the training: the path from face to noise becomes a straight line, so the way back can be walked in big steps. Stable Diffusion 3 and Flux are trained this way.

## The idea

DDPM moves a face to noise along a curve set by its schedule. Flow matching uses the simplest path there is, a straight line:

```
x_t = (1 - t) * x0 + t * eps

  x0    a face (the data)
  eps   Gaussian noise, the same size as the face
  t     a number from 0 (the face) to 1 (pure noise)
  x_t   the point a fraction t of the way from the face to the noise
```

![paths](figures/paths.png)

Along a straight line the direction of travel is the same everywhere: `noise - face`. That direction, the *velocity*, is what the network learns to predict:

```
v = eps - x0                                  the velocity: where the line goes, per unit of t

loss = || v_theta(x_t, t) - (eps - x0) ||^2

  v_theta(x_t, t)   the network's guess of the velocity at point x_t and time t
  || ... ||^2       squared error, averaged over all pixels
```

To generate, start at noise (`t = 1`) and keep stepping against the predicted velocity until `t = 0` (Euler's method):

```
x_{t - dt} = x_t - dt * v_theta(x_t, t)

  dt   the step size: 1 / steps, e.g. 0.02 for 50 steps
```

The papers put the noise at `t = 0` and the data at `t = 1`. Here it is flipped, so that `t = 1` is noise as in DDPM (and Stable Diffusion 3). Nothing else changes, only the sign of the velocity.

Each face is joined to its own noise by a straight line, but many such lines cross. At a point where they cross, the network can only predict their average direction, so the paths it actually follows bend a little. That is why one step is still not enough.

You can see this on points in 2D, where paths can be drawn. Two tiny networks learn 8 blobs of points (grey), one with DDPM's loss and one with flow matching's, and both start from the same 150 noise points (red). The top row follows each sampler for 100 steps:

![trajectories](figures/trajectories.png)

The DDIM paths (left) are curvy: many first drift sideways or outward and only turn towards a blob near the end. The flow matching paths (right) are close to straight lines, but not perfectly: they bend a little near the end, as each one picks a blob, and a few samples end up between blobs or near the centre. With only 5 steps (bottom row), DDIM's paths are jagged, several shoot far out, and most samples land in a heap in the middle. Flow matching's samples land at the right distance, on a ring through the blobs, but smeared between them: closer, not yet right.

## How it differs from DDPM

| | DDPM / DDIM | Flow matching |
|---|---|---|
| Path from face to noise | curved, set by `betas` | straight line |
| The network predicts | the noise | the velocity, `noise - face` |
| Time | 1000 integer steps | any `t` between 0 and 1 |
| Schedule | `betas`, `alpha_bars` | none |
| Sampling | DDIM's update rule | Euler: `x = x - dt * velocity`, repeated |

Everything else is the same as DDPM: the network, the data, 80k iterations, batch 64, learning rate, EMA. Only what the network is asked changes.

## The code

[`flow.py`](flow.py) is the whole method:

| Paper | Code | What it does |
|---|---|---|
| Lipman et al., Section 4.1 (the optimal transport path, with `sigma_min = 0`) | `add_noise` | a point on the straight line between face and noise |
| Lipman et al., Eq. 23; Liu et al., Eq. 1 | `loss` | random face, random `t`, predict the velocity, mean squared error |
| Liu et al., Section 2 (Euler steps) | `sample` | Euler steps from noise (`t = 1`) to face (`t = 0`) |

The network gets `t * 1000`, so its time input covers the same range as in DDPM. [`train.py`](train.py) is DDPM's training loop with `flow.loss` in place of `ddpm.loss`. [`figures.py`](figures.py) draws the figures on this page.

```bash
uv run python -m flow_matching.train      # 80k iterations, ~12 hours on an M5 Pro
uv run python -m flow_matching.figures
```

## What to look at

**Two ways from a face to noise** (`paths.png`, above). The top row is DDPM's path, the middle row flow matching's straight line, at the same eleven values of `t`. DDPM's face is almost gone by `t = 0.4`, and the rest of its path is nearly pure noise. On the straight line the face fades evenly and is still faintly visible at `t = 0.6`. The curves below say the same: DDPM's "how much noise" shoots up early and then flattens near 1, while flow matching's two amounts are straight lines that cross at `t = 0.5`.

**Straight vs curved paths** (`trajectories.png`, above). Look at the shape of the lines, not just where they end. With 100 steps both methods find the blobs, but only flow matching gets there along almost straight lines. With 5 steps the straighter paths pay off: flow matching lands near the data, DDIM does not. That is the whole bet of flow matching, on a scale where you can see it.

**Faces** (`samples.png`). 32 faces from the trained model, 50 Euler steps each. Same network, same budget as DDPM, and about as good: most are clean faces, a few have smeared hair or odd backgrounds.

![samples](figures/samples.png)

**Few steps** (`steps.png`). The same three noises through DDIM on the trained DDPM, and through flow matching, at 1 to 50 steps.

![steps](figures/steps.png)

Three things to see:

- At 1 and 2 steps DDIM gives coloured noise. Flow matching gives a blurry average face: one big step along the predicted velocity lands at the average of all the faces that noise could become. Wrong, but on the right side of the line.
- At 5 steps flow matching is already a clean (soft) face; DDIM's are grainy or broken. This is the straight-path payoff from `trajectories.png`, now on faces.
- From the same noise, two separately trained networks end up at nearly the same face (rows 1-2 and 5-6). The noise decides most of the face, not the method. The middle pair only matches at 10+ steps: early on, flow matching heads for a different face before it settles.

By 20 steps the two look alike. Flow matching's advantage is the 2-to-10-step range, which is what the next step, consistency models, pushes down to 1.

## Simplifications and limits

Faithful to the papers:

- The straight path between data and noise (Lipman et al.'s optimal transport path with `sigma_min = 0`, which is also rectified flow's path).
- The network predicts the velocity, `eps - x0`, with a plain mean squared error.
- `t` is drawn uniformly between 0 and 1.
- Sampling with Euler steps.
- The same network and training budget as DDPM, so the two can be compared fairly.

Simplified, or different:

- `t` is flipped: noise at `t = 1`, not `t = 0`.
- The network gets `t * 1000`, to reuse DDPM's time embedding unchanged.
- No reflow. Rectified flow has a second stage: generate pairs of (noise, sample) with the trained model and train again on those, which makes the paths much straighter. Only the first stage is here.
- No fancy ODE solver. The papers also use adaptive solvers such as dopri5; here it is only Euler.
- Uniform `t`. Stable Diffusion 3 draws `t` from a logit-normal distribution, so more training goes to the middle values of `t`.
- 64x64 faces, a 9M-parameter UNet, 80k iterations, as in DDPM.

Where it falls short:

- The paths are only roughly straight (see `trajectories.png`), so 1 or 2 steps still fail.
- The faces are judged by eye; there is no FID.
- 1 and 2 steps give a blurry average face, not a real one.

**Next:** [consistency models](../consistency/) distil a trained model into one that jumps from noise to a face in one step.
