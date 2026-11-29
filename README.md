# diffusion-playground

Learning diffusion models by building them, one paper at a time, in plain PyTorch on CelebA faces (64×64).

![samples](ddpm/figures/samples.png)

*Faces made from pure noise by the DDPM in [`ddpm/`](ddpm/): a 9M-parameter network, 80k training iterations on a laptop.*

## Plan

Four steps, in the order the research happened. Each one keeps what came before and changes one thing.

| Step | Paper | New idea | What it shows | Status |
|---|---|---|---|---|
| [`ddpm/`](ddpm/) | Ho et al., 2020 | Destroy images with noise step by step; train a network to predict the noise; generate by removing it, 1000 times | how a face emerges from noise, what the network actually predicts | done |
| [`ddim/`](ddim/) | Song et al., 2020 | The same trained DDPM, sampled without the random part of each step, so it can take big jumps | faces in 20–50 steps instead of 1000; the same noise gives the same face at any step count | done |
| `flow_matching/` | Lipman et al., Liu et al., 2022 | Train differently: move in a straight line from noise to image (used by Stable Diffusion 3 and Flux) | why straight paths need fewer steps; how it compares with DDPM at the same budget | next |
| `consistency/` | Song et al., 2023 | Distil the DDPM into a model that jumps from noise to image in one step | one-step faces, and what is lost compared with many steps | later |

Each folder has the method in one short file, a `train.py` if it needs training, a `figures.py`, and a README that explains the idea through its figures. [`shared/`](shared/) holds the data loading, the UNet and the plotting helpers, the same for every step.

## DDPM vs DDIM

DDIM trains nothing new. It takes the DDPM network as it is and only changes how a step is taken: DDPM adds fresh random noise at every step, DDIM adds none. That one change lets it skip steps.

![ddpm vs ddim](ddim/figures/steps.png)

*Same three starting noises at 10 to 1000 steps. `eta = 1` adds noise at each step like DDPM: a different face every time. `eta = 0` is DDIM: the same face at any step count, already good at 20.*

| | DDPM | DDIM |
|---|---|---|
| Training | 80k iterations, ~12 h | none: reuses the DDPM network |
| Steps per face | 1000 | 20–50 |
| Time for 3 faces (M5 Pro) | 12.3 s | 0.6 s at 50 steps |
| Same starting noise twice | different faces | the same face |
| What that allows | | blending two noises blends two faces ([`interpolation.png`](ddim/figures/interpolation.png)) |

DDIM makes sampling fast but leaves the network and its training alone. The next two steps change those: flow matching trains the network to follow straighter paths, and consistency models distil it into a single step.

## Setup

```bash
uv run python -m shared.data     # downloads CelebA once (1.4 GB) -> data/celeba64.npy
uv run python -m ddpm.train      # ~12 h on an M5 Pro; draws ddpm/figures/ at the end
uv run python -m ddim.figures    # a few minutes; uses the trained DDPM
```

Runs on Apple silicon (`mps`), CUDA or CPU. Training output (checkpoints, sample grids) goes to `runs/`, which is not committed; the figures each README uses are. CelebA is for non-commercial research only and is not included in this repo.
