# diffusion-playground

Learning diffusion models by building them, one paper at a time, in plain PyTorch on CelebA faces (64×64).

## Plan

Four steps, in the order the research happened. Each one keeps what came before and changes one thing.

| Step | Paper | New idea | What it will show | Status |
|---|---|---|---|---|
| [`ddpm/`](ddpm/) | Ho et al., 2020 | Destroy images with noise step by step; train a network to predict the noise; generate by removing it, 1000 times | how a face emerges from noise, what the network actually predicts | built, trained |
| [`ddim/`](ddim/) | Song et al., 2020 | The same trained DDPM, sampled without the random part of each step, so it can take big jumps | faces in 10–50 steps instead of 1000; the same noise gives the same face at any step count | built |
| `flow_matching/` | Lipman et al., Liu et al., 2022 | Train differently: move in a straight line from noise to image (used by Stable Diffusion 3 and Flux) | why straight paths need fewer steps; how it compares with DDPM at the same budget | later |
| `consistency/` | Song et al., 2023 | Distil the DDPM into a model that jumps from noise to image in one step | one-step faces, and what is lost compared with many steps | later |

Each folder has the method in one short file, a `train.py` if it needs training, a `figures.py`, and a README that explains the idea through its figures. [`shared/`](shared/) holds the data loading, the UNet and the plotting helpers, the same for every step.

## Setup

```bash
uv run python -m shared.data     # downloads CelebA once (1.4 GB) -> data/celeba64.npy
uv run python -m ddpm.train      # then each step's train.py; figures are drawn at the end
```

Runs on Apple silicon (`mps`), CUDA or CPU. Training output (checkpoints, sample grids) goes to `runs/`, which is not committed; the figures each README uses are. CelebA is for non-commercial research only and is not included in this repo.
