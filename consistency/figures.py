"""Figures that show what consistency distillation buys. Saved to consistency/figures/ (committed, unlike runs/).

  uv run python -m consistency.figures    # train.py also runs this when it finishes

toy.png needs nothing (it trains tiny networks on 2D points, on the CPU).
The face figures need runs/consistency/model.pt, and steps.png also the trained DDPM
(runs/ddpm/model.pt) to compare against.
"""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from consistency import consistency
from ddim import ddim
from ddpm import ddpm
from flow_matching.figures import ToyNet, toy_data, train_toy  # the 2D toy setup from flow matching
from shared import plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/consistency")
DDPM_RUN = Path("runs/ddpm")


def times(k):
    """k sampling times for Algorithm 1: 999 first, then evenly spaced, e.g. k = 4 -> 999, 749, 499, 249.
    The paper picks them by a search for the best FID; even spacing is the simple guess."""
    return torch.linspace(999, 0, k + 1)[:-1].round().long().tolist()


# --- 2D toy: DDIM in one step vs the distilled model in one step ---------------------
# Same 8 blobs as flow_matching/figures.py. A ToyNet is trained with DDPM's loss (the teacher),
# then a copy of it is distilled with consistency.loss, the exact function train.py uses.

def distil_toy(teacher, iters=4000, lr=1e-4, seed=0):
    """Algorithm 2 on the toy data, like train.py but on the CPU and with batches of 512 points."""
    g = torch.Generator().manual_seed(seed)
    teacher = teacher.eval().requires_grad_(False)
    model = copy.deepcopy(teacher).requires_grad_(True)
    target = copy.deepcopy(teacher)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(iters):
        loss = consistency.loss(model, target, teacher, toy_data(512, g))
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for tg, m in zip(target.parameters(), model.parameters()):
                tg.lerp_(m, 0.05)  # mu = 0.95, as in train.py
    return model.eval()


def toy_nets():
    """The toy teacher and its distilled student. CPU, about a minute."""
    with torch.random.fork_rng(devices=[]):  # the losses use the global generator; keep it from leaking out
        torch.manual_seed(0)
        teacher = train_toy(ddpm.loss)
        student = distil_toy(teacher)
    return teacher, student


def distance_to_blobs(x):
    """Mean distance from each 2D point to the nearest of the 8 blob centres (data itself: about 0.06)."""
    angle = torch.arange(8) * (2 * torch.pi / 8)
    centres = 0.7 * torch.stack([angle.cos(), angle.sin()], 1)
    return torch.cdist(x.flatten(1), centres).min(1).values.mean().item()


def toy():
    teacher, student = toy_nets()
    g = torch.Generator().manual_seed(1)
    data_pts = toy_data(2000, g).flatten(1)
    noise = torch.randn(500, 2, 1, 1, generator=g)
    panels = {
        "DDIM, 1 step": ddim.sample(teacher, 500, 1, 0.0, x=noise),
        "DDIM, 20 steps (the teacher's answer)": ddim.sample(teacher, 500, consistency.N, 0.0, x=noise),
        "consistency model, 1 step": consistency.sample(student, 500, times(1), x=noise),
        "consistency model, 2 steps": consistency.sample(student, 500, times(2), x=noise,
                                                         generator=torch.Generator().manual_seed(2)),
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (name, x) in zip(axes, panels.items()):
        ax.scatter(*data_pts.T, s=2, c="0.75", label="data")
        ax.scatter(*x.flatten(1).T, s=4, c="k", label="samples")
        ax.set_title(f"{name}\ndistance to nearest blob {distance_to_blobs(x):.3f}", fontsize=10)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left", markerscale=3)
    plots.save(fig, OUT / "toy.png")
    return {k: distance_to_blobs(v) for k, v in panels.items()}


# --- Faces --------------------------------------------------------------------------

def load(run, device):
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(run / "model.pt", map_location=device)["ema"])
    return model


def steps(model, ddpm_model, device):
    """The key figure: the same three noises with 1, 2 and 4 network calls,
    DDIM on the DDPM network against the distilled consistency model.
    The last column is DDIM with 20 steps: the face the consistency model was taught to jump to."""
    counts = [1, 2, 4]
    noise = torch.randn(3, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    fig, axes = plt.subplots(6, len(counts) + 1, figsize=(1.5 * (len(counts) + 1), 9.5))
    for j, c in enumerate(counts + [consistency.N]):
        ddim_x = ddim.sample(ddpm_model, 3, c, 0.0, device, x=noise).cpu()
        cm_x = consistency.sample(model, 3, times(c), device, x=noise,
                                  generator=torch.Generator().manual_seed(2)).cpu() if c in counts else None
        for i in range(3):
            plots.show(axes[2 * i, j], ddim_x[i:i + 1], 1, f"{c} step{'s' * (c > 1)}" if i == 0 else None)
            if cm_x is None:
                axes[2 * i + 1, j].axis("off")
            else:
                plots.show(axes[2 * i + 1, j], cm_x[i:i + 1], 1)
    for i in range(3):
        axes[2 * i, 0].text(-8, 32, "DDIM", ha="right", va="center", fontsize=9)
        axes[2 * i + 1, 0].text(-8, 32, "consistency", ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "steps.png")


def samples(model, device):
    """32 faces, one network call each."""
    noise = torch.randn(32, 3, 64, 64, generator=torch.Generator().manual_seed(4))
    plots.save_samples(consistency.sample(model, 32, times(1), device, x=noise), OUT / "samples.png")


def make_all():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    print("toy, mean distance to the nearest blob:", toy())
    if (RUN / "model.pt").exists():
        model = load(RUN, device)
        samples(model, device)
        if (DDPM_RUN / "model.pt").exists():
            steps(model, load(DDPM_RUN, device), device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
