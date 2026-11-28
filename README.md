# diffusion-playground

Learning diffusion models by building them, one paper at a time, in plain PyTorch on CelebA faces (64×64).

| Folder | Paper | New idea |
|---|---|---|
| [`ddpm/`](ddpm/) | Ho et al., 2020 | add noise step by step, learn to remove it |
| `ddim/` | Song et al., 2020 | same model, far fewer steps |
| `flow_matching/` | Lipman et al., Liu et al., 2022 | straight paths from noise to image |
| `consistency/` | Song et al., 2023 | one step |

Each folder has the method in one short file, a training script, the figures, and a README explaining what they show. [`shared/`](shared/) holds the data loading, the UNet and the plotting helpers.

## Setup

```bash
uv run python -m shared.data     # downloads CelebA once (1.4 GB) -> data/celeba64.npy
```

Runs on Apple silicon (`mps`), CUDA or CPU. CelebA is for non-commercial research only and is not included in this repo.
