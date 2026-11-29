# Flow matching

Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022, and Liu et al., [Flow Straight and Fast](https://arxiv.org/abs/2209.03003) (rectified flow), 2022.

[DDIM](../ddim/) made sampling faster without touching training. Flow matching changes the training: the path from face to noise becomes a straight line, so the way back can be walked in big steps. Stable Diffusion 3 and Flux are trained this way.

## The idea

DDPM moves a face to noise along a curve set by its schedule. Flow matching uses the simplest path there is, a straight line:

```
x_t = (1 - t) * face + t * noise        t from 0 (face) to 1 (noise)
```

![paths](figures/paths.png)

Along a straight line the direction of travel is the same everywhere: `noise - face`. That direction, the *velocity*, is what the network learns to predict. To generate, start at noise (`t = 1`) and keep stepping against the predicted velocity until `t = 0`.

Each face is joined to its own noise by a straight line, but many such lines cross. At a point where they cross, the network can only predict their average direction, so the paths it actually follows bend a little. That is why one step is still not enough.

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

| Code | What it does |
|---|---|
| `add_noise` | a point on the straight line between face and noise |
| `loss` | random face, random `t`, predict the velocity, mean squared error |
| `sample` | Euler steps from noise (`t = 1`) to face (`t = 0`) |

The papers put noise at `t = 0` and the face at `t = 1`; here it is flipped so that `t = 1` is noise, as in DDPM. The network gets `t * 1000`, so its time input covers the same range as in DDPM.

```bash
uv run python -m flow_matching.train      # 80k iterations, ~12 hours on an M5 Pro
uv run python -m flow_matching.figures
```

## What to look at

<!-- filled in once the model is trained: samples.png, steps.png -->
