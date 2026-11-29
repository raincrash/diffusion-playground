"""Figures that show what DDIM changes. Saved to ddim/figures/ (committed, unlike runs/).

  uv run python -m ddim.figures    # needs the trained DDPM: runs/ddpm/model.pt

There is no ddim/train.py: DDIM reuses the DDPM network as it is.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ddim import ddim
from shared import plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
DDPM_RUN = Path("runs/ddpm")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def steps(model, device):
    """The same three starting noises, sampled with fewer and fewer steps.
    eta = 1 (random at every step, like DDPM) against eta = 0 (DDIM, no randomness)."""
    counts = [10, 20, 50, 100, 1000]
    torch.manual_seed(0)
    noise = torch.randn(3, 3, 64, 64)
    rows = {}
    seconds = {}
    for eta in (1.0, 0.0):
        for c in counts:
            torch.manual_seed(1)  # same extra randomness for every eta = 1 run
            sync(device)
            tick = time.time()
            rows[eta, c] = ddim.sample(model, 3, c, eta, device, x=noise).cpu()
            sync(device)
            seconds[c] = time.time() - tick  # the eta = 0 timing is the one that stays
    fig, axes = plt.subplots(6, len(counts), figsize=(1.5 * len(counts), 9.5))
    for j, c in enumerate(counts):
        for i in range(3):
            for k, eta in enumerate((1.0, 0.0)):
                title = f"{c} steps\n{seconds[c]:.1f} s" if i == 0 and k == 0 else None
                plots.show(axes[2 * i + k, j], rows[eta, c][i:i + 1], 1, title)
    for i in range(3):
        axes[2 * i, 0].text(-8, 32, "eta = 1\n(like DDPM)", ha="right", va="center", fontsize=9)
        axes[2 * i + 1, 0].text(-8, 32, "eta = 0\n(DDIM)", ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "steps.png")


def slerp(a, b, w):
    """Walk along the sphere between two noises, so every point in between is still plausible noise."""
    theta = torch.acos((a * b).sum() / (a.norm() * b.norm()))
    return (torch.sin((1 - w) * theta) * a + torch.sin(w * theta) * b) / torch.sin(theta)


def interpolation(model, device):
    """With eta = 0 the starting noise is a code for the face. Blend two codes, get a blend of faces."""
    weights = torch.linspace(0, 1, 9)
    torch.manual_seed(2)
    fig, axes = plt.subplots(3, 1, figsize=(9, 3.6))
    for ax in axes:
        a, b = torch.randn(2, 3, 64, 64)
        x = torch.stack([slerp(a, b, w) for w in weights])
        plots.show(ax, ddim.sample(model, len(x), 50, 0.0, device, x=x), len(x))
    plots.save(fig, OUT / "interpolation.png")


def make_all():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(DDPM_RUN / "model.pt", map_location=device)["ema"])
    steps(model, device)
    interpolation(model, device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
