"""Figures that show how DDPM works. Saved to ddpm/figures/ (committed, unlike runs/).

  uv run python -m ddpm.figures    # train.py also runs this when it finishes

The first two only need the data. The rest need a trained model (runs/ddpm/model.pt)
and are skipped until there is one.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ddpm import ddpm
from shared import data, plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/ddpm")


def schedule():
    """How much of the original image is left at each step."""
    t = range(ddpm.T)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1.plot(t, ddpm.betas)
    ax1.set_title("beta_t: noise added at each step")
    ax2.plot(t, ddpm.alpha_bars.sqrt(), label="sqrt(alpha_bar): how much image")
    ax2.plot(t, (1 - ddpm.alpha_bars).sqrt(), label="sqrt(1 - alpha_bar): how much noise")
    ax2.set_title("x_t = sqrt(alpha_bar) x0 + sqrt(1 - alpha_bar) noise")
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.set_xlabel("step t")
        ax.grid(alpha=0.3)
    plots.save(fig, OUT / "schedule.png")


def forward(images):
    """Two real faces being destroyed by the forward process."""
    steps = [0, 50, 100, 200, 300, 500, 700, 999]
    torch.manual_seed(0)
    x0 = data.get_batch(images, 2)
    eps = torch.randn_like(x0)
    fig, axes = plt.subplots(2, len(steps), figsize=(1.3 * len(steps), 3))
    for j, s in enumerate(steps):
        x_t = ddpm.add_noise(x0, torch.full((2,), s), eps)
        for i in range(2):
            plots.show(axes[i, j], x_t[i:i + 1], 1, f"t = {s}" if i == 0 else None)
    plots.save(fig, OUT / "forward.png")


def what_the_network_sees(model, images, device):
    """At a few noise levels: the noisy input, the noise that was really added,
    the noise the network predicted, and the clean image that prediction implies."""
    steps = [50, 250, 500, 750, 950]
    torch.manual_seed(1)
    x0 = data.get_batch(images, 1).repeat(len(steps), 1, 1, 1).to(device)
    t = torch.tensor(steps, device=device)
    eps = torch.randn_like(x0)
    x_t = ddpm.add_noise(x0, t, eps)
    with torch.no_grad():
        eps_pred = model(x_t, t)
    rows = [("noisy input x_t", x_t), ("true noise", eps / 3), ("predicted noise", eps_pred / 3),
            ("guess of x0", ddpm.predict_x0(x_t, t, eps_pred))]
    fig, axes = plt.subplots(len(rows), len(steps), figsize=(1.6 * len(steps), 1.7 * len(rows)))
    for i, (name, x) in enumerate(rows):
        for j, s in enumerate(steps):
            plots.show(axes[i, j], x[j:j + 1], 1, f"t = {s}" if i == 0 else None)
        axes[i, 0].text(-8, 32, name, ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "what_the_network_sees.png")


def error_per_step(model, images, device):
    """How wrong the noise prediction is at each step, averaged over many faces."""
    torch.manual_seed(2)
    x0 = data.get_batch(images, 64).to(device)
    steps = list(range(0, ddpm.T, 25))
    errors = []
    with torch.no_grad():
        for s in steps:
            t = torch.full((len(x0),), s, device=device)
            eps = torch.randn_like(x0)
            errors.append(((model(ddpm.add_noise(x0, t, eps), t) - eps) ** 2).mean().item())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(steps, errors)
    ax.set_xlabel("step t")
    ax.set_ylabel("mean squared error of predicted noise")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    plots.save(fig, OUT / "error_per_step.png")


def denoising(model, device):
    """Generating three faces: the image at each step, and the network's guess of the end result."""
    trace = []
    torch.manual_seed(3)
    ddpm.sample(model, 3, device, trace=trace)
    steps = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 0]
    by_step = {t: (x_t, x0) for t, x_t, x0 in trace}
    fig, axes = plt.subplots(6, len(steps), figsize=(1.3 * len(steps), 8))
    for j, s in enumerate(steps):
        x_t, x0 = by_step[s]
        for i in range(3):
            plots.show(axes[2 * i, j], x_t[i:i + 1], 1, f"t = {s}" if i == 0 else None)
            plots.show(axes[2 * i + 1, j], x0[i:i + 1], 1)
    for i in range(3):
        axes[2 * i, 0].text(-8, 32, "x_t", ha="right", va="center", fontsize=9)
        axes[2 * i + 1, 0].text(-8, 32, "guess", ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "denoising.png")


def training():
    """Loss over training, and the same starting noise sampled at several points in training."""
    rows = [line.split(",") for line in (RUN / "log.csv").read_text().split()[1:]]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([float(i) for i, _ in rows], [float(l) for _, l in rows], alpha=0.4)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    plots.save(fig, OUT / "loss.png")

    grids = sorted(RUN.glob("samples-*.png"))
    picks = [grids[round(i * (len(grids) - 1) / 5)] for i in range(6)] if len(grids) >= 6 else grids
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 1.15 * len(picks)), squeeze=False)
    for ax, path in zip(axes[:, 0], picks):
        ax.imshow(plt.imread(path))
        ax.axis("off")
        ax.text(-10, 60, f"iter {int(path.stem.split('-')[1])}", ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "training.png")


def samples(model, device):
    torch.manual_seed(4)
    plots.save_samples(ddpm.sample(model, 32, device), OUT / "samples.png")


def make_all(images=None):
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    images = data.load() if images is None else images
    schedule()
    forward(images)
    if (RUN / "model.pt").exists():
        model = UNet().to(device).eval()
        model.load_state_dict(torch.load(RUN / "model.pt", map_location=device)["ema"])
        what_the_network_sees(model, images, device)
        error_per_step(model, images, device)
        denoising(model, device)
        training()
        samples(model, device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
