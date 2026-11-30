"""Figures that show what flow matching changes. Saved to flow_matching/figures/ (committed, unlike runs/).

  uv run python -m flow_matching.figures    # train.py also runs this when it finishes

paths.png only needs the data. trajectories.png needs nothing: it trains two tiny
networks on 2D toy points on the CPU (about a minute). The rest need runs/flow_matching/model.pt,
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
    with torch.random.fork_rng(devices=[]):  # keep this seed from leaking into anything else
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


# --- Straight vs curved paths, on 2D toy data ----------------------------------------
# Faces have 12,288 numbers each, too many to draw a path through. Points in 2D can be drawn,
# so here two tiny networks learn 8 blobs of points with the real losses and samplers:
# one with DDPM's loss (sampled with DDIM), one with flow matching's.
# A 2D point is stored as a (2, 1, 1) "image", because ddpm.at shapes t as (-1, 1, 1, 1).

class ToyNet(torch.nn.Module):
    """A small MLP standing in for the UNet: (point, time) -> 2 numbers (noise or velocity)."""

    def __init__(self, width=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 + 16, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, 2))

    def forward(self, x, t):
        # Both losses pass time on DDPM's scale (0..999 or t * 1000); divide to get roughly [0, 1],
        # then spread it over a few sines and cosines (like the UNet's time embedding) so small
        # changes in t are easy to see.
        freqs = torch.pi * 2.0 ** torch.arange(8)
        t = t.float()[:, None] / 1000 * freqs
        h = torch.cat([x.flatten(1), t.sin(), t.cos()], 1)
        return self.net(h).view_as(x)


def toy_data(n, generator):
    """n points from 8 small blobs on a circle of radius 0.7, shape (n, 2, 1, 1)."""
    k = torch.randint(8, (n,), generator=generator)
    angle = k * (2 * torch.pi / 8)
    centres = 0.7 * torch.stack([angle.cos(), angle.sin()], 1)
    return (centres + 0.05 * torch.randn(n, 2, generator=generator)).view(n, 2, 1, 1)


def train_toy(loss_fn, iters=10_000, seed=0):
    """Train a ToyNet with one of the repo's losses, unchanged. CPU, about half a minute."""
    g = torch.Generator().manual_seed(seed)
    model = ToyNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(iters):
        loss = loss_fn(model, toy_data(512, g))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def flow_path(model, x, steps):
    """flow.sample, step by step, keeping every x. Same maths as flow_matching/flow.py `sample`."""
    xs = [x]
    ts = torch.linspace(1, 0, steps + 1)
    for t, t_next in zip(ts[:-1], ts[1:]):
        v = model(x, t.expand(len(x)) * 1000)
        x = x + (t_next - t) * v
        xs.append(x)
    xs[-1] = xs[-1].clamp(-1, 1)
    return torch.stack(xs)  # (steps + 1, n, 2, 1, 1)


@torch.no_grad()
def ddim_path(model, x, steps):
    """ddim.sample with eta = 0, step by step, keeping every x. Same maths as ddim/ddim.py `sample`."""
    xs = [x]
    ts = ddim.timesteps(steps)
    for i, s in enumerate(ts):
        t = torch.full((len(x),), s, dtype=torch.long)
        eps = model(x, t)
        x0 = ddpm.predict_x0(x, t, eps)
        ab_prev = ddpm.alpha_bars[ts[i + 1]].item() if i + 1 < len(ts) else 1.0
        x = ab_prev ** 0.5 * x0 + (1 - ab_prev) ** 0.5 * eps  # eta = 0: sigma = 0, no fresh noise
        xs.append(x)
    xs[-1] = xs[-1].clamp(-1, 1)
    return torch.stack(xs)


def trajectories():
    """Paths from the same starting noise to the data: DDIM on a DDPM-trained toy net, and flow matching.
    Needs no trained model; trains two tiny MLPs on CPU (about a minute in all)."""
    # fork_rng: the losses draw t and noise from the global generator; keep that from leaking out.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        nets = {"DDIM (DDPM's loss)": train_toy(ddpm.loss), "flow matching": train_toy(flow.loss)}
    g = torch.Generator().manual_seed(1)
    data_pts = toy_data(2000, g).flatten(1)
    noise = torch.randn(150, 2, 1, 1, generator=g)

    rows = [100, 5]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 10.5))
    for j, (name, net) in enumerate(nets.items()):
        trace = ddim_path if j == 0 else flow_path
        sampler = (lambda m, n, s, x: ddim.sample(m, n, s, 0.0, x=x)) if j == 0 else \
                  (lambda m, n, s, x: flow.sample(m, n, s, x=x))
        for i, steps in enumerate(rows):
            path = trace(net, noise, steps)
            # The step-by-step copy must land exactly where the real sampler does.
            # (A warning, not an assert: this runs at the end of training and must not stop the other figures.)
            if not torch.allclose(path[-1], sampler(net, len(noise), steps, noise), atol=1e-5):
                print("warning: trajectories.png paths don't match the real sampler")
            path = path.flatten(2)  # (steps + 1, n, 2)
            ax = axes[i, j]
            ax.scatter(*data_pts.T, s=2, c="0.75", label="data")
            ax.plot(path[:, :, 0], path[:, :, 1], c="C0" if j == 0 else "C1", lw=0.6, alpha=0.5)
            ax.scatter(*path[0].T, s=6, c="C3", label="starting noise")
            ax.scatter(*path[-1].T, s=8, c="k", label="sample", zorder=3)
            ax.set_title(f"{name}, {steps} step{'s' * (steps > 1)}", fontsize=10)
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper left", markerscale=3)
    plots.save(fig, OUT / "trajectories.png")


def load(run, device):
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device)["ema"])
    return model


def steps(model, ddpm_model, device):
    """Few steps: DDIM on the trained DDPM against flow matching, at the same step counts.
    Same noise for both; compare how clean they are."""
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
    trajectories()  # 2D toy data, trains its own tiny networks on CPU
    if (RUN / "model.pt").exists():
        model = load(RUN, device)
        samples(model, device)
        if (DDPM_RUN / "model.pt").exists():
            steps(model, load(DDPM_RUN, device), device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
