# diffusion-playground

From 1000 steps to 1: the main diffusion speed-ups, implemented from scratch in plain PyTorch and compared on CelebA faces at 64×64.

A toy project for learning. Each file is one idea, short enough to read top to bottom.

<!-- results/grid.png: one row of samples per method -->

## Methods

| File | Method | Steps |
|---|---|---|
| `ddpm.py` | DDPM: predict the noise, remove it step by step | 1000 |
| `ddim.py` | DDIM: same model, deterministic sampler | 10–100 |
| `flow_matching.py` | Flow matching: learn straight paths from noise to image | 1–100 |
| `progressive.py` | Progressive distillation: student does two teacher steps in one, repeat | 64 → 2 |
| `consistency.py` | Consistency distillation: jump from any noise level to the image | 1–2 |

Shared pieces: `data.py` (CelebA, center-cropped and resized to 64×64), `unet.py` (small UNet, 9M params), `train.py`, `evaluate.py` (FID + speed), `compare.py` (results table and plots), `visualize.py` (figures for understanding each method), `plots.py` (matplotlib helpers), `utils.py`.

## Run

```bash
uv run data.py                     # download + preprocess CelebA once (1.4 GB -> data/celeba64.npy)
uv run train.py --method ddpm
uv run train.py --method flow
uv run train.py --method progressive --teacher runs/ddpm/model.pt
uv run train.py --method consistency --teacher runs/ddpm/model.pt
uv run compare.py                  # FID + timing for every model, plots in results/
uv run visualize.py all            # figures in results/figures/
```

A stopped `train.py` resumes when you run the same command again. Add `--fake` to check the code on random images.

## Figures

| `visualize.py` | Shows |
|---|---|
| `schedule` | signal vs noise over t, DDPM vs flow matching |
| `forward` | a real face being noised, both ways |
| `trajectory` | x_t and the model's x0 guess at every sampling step |
| `steps` | same starting noise at 1–100 steps |
| `losses` | every training curve |
| `progress` | same noise at every checkpoint: faces appearing during training; one row per progressive round |

Figures land in `results/figures/` and are committed, so the repo shows how each method behaves without retraining.

Runs on Apple silicon (`mps`), CUDA or CPU.

## Results

<!-- results/fid_vs_steps.png, results/time_vs_steps.png -->

| Method | Steps | FID-10k | s / image |
|---|---|---|---|
| DDPM | 1000 | | |
| DDIM | 50 | | |
| DDIM | 10 | | |
| Flow matching | 10 | | |
| Progressive | 4 | | |
| Consistency | 1 | | |

All models share the same small UNet and training budget, so the numbers compare methods with each other, not with the papers. FID is measured against 10k real CelebA images.

## Data

[CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (202,599 aligned faces), loaded from the [`nielsr/CelebA-faces`](https://huggingface.co/datasets/nielsr/CelebA-faces) mirror (1.4 GB). CelebA is for non-commercial research only; it is not included in this repo.

## Papers

- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020
- Song et al., [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2020
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022; Liu et al., [Rectified Flow](https://arxiv.org/abs/2209.03003), 2022
- Salimans & Ho, [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512), 2022
- Song et al., [Consistency Models](https://arxiv.org/abs/2303.01469), 2023
