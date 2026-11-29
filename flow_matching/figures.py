"""Figures that show what flow matching changes. Saved to flow_matching/figures/ (committed, unlike runs/).

  uv run python -m flow_matching.figures    # train.py also runs this when it finishes

paths.png only needs the data. The rest need runs/flow_matching/model.pt,
and steps.png also the trained DDPM (runs/ddpm/model.pt) to compare against.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ddim import ddim
from ddpm import ddpm
from flow_matching import flow
from shared import data, plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/flow_matching")
DDPM_RUN = Path("runs/ddpm")


def paths(images):
    """One face on its way to noise: along DDPM's schedule, and along flow matching's straight line."""
    ts = torch.linspace(0, 1, 11)
    torch.manual_seed(0)
    x0 = data.get_batch(images, 1).repeat(len(ts), 1, 1, 1)
    eps = torch.randn_like(x0)
    along_ddpm = ddpm.add_noise(x0, (ts * (ddpm.T - 1)).round().long(), eps)
    along_line = flow.add_noise(x0, ts, eps)

    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), height_ratios=[1, 1, 2])
    plots.show(axes[0], along_ddpm, len(ts), "DDPM:  sqrt(alpha_bar) x0 + sqrt(1 - alpha_bar) noise")
    plots.show(axes[1], along_line, len(ts), "flow matching:  (1 - t) x0 + t noise")
    ax = axes[2]
    ab = ddpm.alpha_bars
    s = torch.linspace(0, 1, ddpm.T)
    ax.plot(s, ab.sqrt(), "C0", label="DDPM: how much face")
    ax.plot(s, (1 - ab).sqrt(), "C0--", label="DDPM: how much noise")
    ax.plot(s, 1 - s, "C1", label="flow matching: how much face")
    ax.plot(s, s, "C1--", label="flow matching: how much noise")
    ax.set_xlabel("t (DDPM's step / 1000)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plots.save(fig, OUT / "paths.png")


def load(run, device):
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device)["ema"])
    return model


def steps(model, ddpm_model, device):
    """Few steps: DDIM on the trained DDPM against flow matching, at the same step counts.
    The two networks turn the same noise into different faces; compare how clean they are."""
    counts = [1, 2, 5, 10, 20, 50]
    noise = torch.randn(3, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    rows = {}
    for c in counts:
        rows["DDIM", c] = ddim.sample(ddpm_model, 3, c, 0.0, device, x=noise).cpu()
        rows["flow matching", c] = flow.sample(model, 3, c, device, x=noise).cpu()
    fig, axes = plt.subplots(6, len(counts), figsize=(1.5 * len(counts), 9.5))
    for j, c in enumerate(counts):
        for i in range(3):
            for k, name in enumerate(("DDIM", "flow matching")):
                plots.show(axes[2 * i + k, j], rows[name, c][i:i + 1], 1,
                           f"{c} step{'s' * (c > 1)}" if i == 0 and k == 0 else None)
    for i in range(3):
        for k, name in enumerate(("DDIM", "flow\nmatching")):
            axes[2 * i + k, 0].text(-8, 32, name, ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "steps.png")


def samples(model, device):
    noise = torch.randn(32, 3, 64, 64, generator=torch.Generator().manual_seed(4))
    plots.save_samples(flow.sample(model, 32, 50, device, x=noise), OUT / "samples.png")


def make_all(images=None):
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    paths(data.load() if images is None else images)
    if (RUN / "model.pt").exists():
        model = load(RUN, device)
        samples(model, device)
        if (DDPM_RUN / "model.pt").exists():
            steps(model, load(DDPM_RUN, device), device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
