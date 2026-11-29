"""Figures that show what classifier-free guidance does. Saved to guidance/figures/ (committed, unlike runs/).

  uv run python -m guidance.figures    # train.py also runs this when it finishes

toy.png needs nothing: it trains a tiny conditional network on 2D toy points on the CPU
(under a minute). attributes.png and strength.png need the trained model, runs/guidance/model.pt.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from guidance import guidance
from guidance.guidance import label
from shared import plots

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/guidance")
W = 3.0  # the guidance strength for attributes.png; strength.png shows the others


# --- Guidance on 2D toy data -----------------------------------------------------------
# Three overlapping blobs of points, each with a class label. A tiny network learns them
# with the real loss (guidance.loss, label hidden 10% of the time) and is sampled with the
# real sampler (guidance.sample). A 2D point is stored as a (2, 1, 1) "image", because
# ddpm.at shapes t as (-1, 1, 1, 1).

CENTRES = 0.5 * torch.tensor([[0.0, 1.0], [-0.866, -0.5], [0.866, -0.5]])  # on a circle, 120 degrees apart


class ToyNet(torch.nn.Module):
    """A small MLP standing in for GuidedUNet: (point, time, label or none) -> predicted noise.
    Like GuidedUNet, a hidden label is replaced by a learned `null` vector."""

    def __init__(self, n_labels=3, width=256):
        super().__init__()
        self.label = torch.nn.Linear(n_labels, 32)
        self.null = torch.nn.Parameter(torch.zeros(32))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 + 16 + 32, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, 2))

    def forward(self, x, t, c=None, drop=None):
        freqs = torch.pi * 2.0 ** torch.arange(8)
        t = t.float()[:, None] / 1000 * freqs  # time as a few sines and cosines, like the UNet
        if c is None:
            emb = self.null.expand(len(x), -1)
        else:
            emb = self.label(c.float())
            if drop is not None:
                emb = torch.where(drop[:, None], self.null, emb)
        return self.net(torch.cat([x.flatten(1), t.sin(), t.cos(), emb], 1)).view_as(x)


def toy_data(n, generator):
    """n points from 3 wide, overlapping blobs, shape (n, 2, 1, 1), and their one-hot class labels."""
    k = torch.randint(3, (n,), generator=generator)
    x = CENTRES[k] + 0.25 * torch.randn(n, 2, generator=generator)
    return x.view(n, 2, 1, 1), torch.nn.functional.one_hot(k, 3).float()


def train_toy(iters=8000):
    """Train a ToyNet with guidance.loss, unchanged. CPU, well under a minute."""
    g = torch.Generator().manual_seed(0)
    model = ToyNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # fork_rng: the loss draws t, noise and label dropout from the global generator; keep that from leaking out.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for _ in range(iters):
            x, c = toy_data(512, g)
            loss = guidance.loss(model, x, c)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def toy_samples(model, ws=(0, 1, 3), n=600):
    """Samples for each class at each w, from the same noise. Returns the requested classes,
    and {w: points (n, 2)} plus {"none": unconditional points}."""
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(n, 2, 1, 1, generator=g)
    k = torch.arange(n) % 3
    c = torch.nn.functional.one_hot(k, 3).float()
    out = {"none": guidance.sample(model, None, 0, 50, x=noise).flatten(1)}
    for w in ws:
        out[w] = guidance.sample(model, c, w, 50, x=noise).flatten(1)
    return k, out


def toy_stats(k, pts):
    """% of samples nearest to their own class's centre, and how far out they sit along their
    class's direction (the centres are at 0.5: more than that is beyond the blob)."""
    nearest = torch.cdist(pts, CENTRES).argmin(1)
    along = (pts * CENTRES[k] / CENTRES[k].norm(dim=1, keepdim=True)).sum(1)
    return (nearest == k).float().mean().item() * 100, along.mean().item()


def toy(model=None):
    model = train_toy() if model is None else model
    k, out = toy_samples(model)
    data_x, data_k = toy_data(3000, torch.Generator().manual_seed(2))
    data_k = data_k.argmax(1)
    panels = [("data", data_x.flatten(1), data_k)] + \
             [("no label", out["none"], None)] + \
             [(f"w = {w}", out[w], k) for w in (0, 1, 3)]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for ax, (name, pts, cls) in zip(axes, panels):
        if cls is None:
            ax.scatter(*pts.T, s=3, c="0.4")
        else:
            ax.scatter(*pts.T, s=3, c=[f"C{i}" for i in cls])
        if name.startswith("w"):
            pct, along = toy_stats(k, pts)
            name += f"\n{pct:.0f}% nearest their own blob"
        ax.scatter(*CENTRES.T, marker="x", s=60, c="k")
        ax.set_title(name, fontsize=10)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    plots.save(fig, OUT / "toy.png")


# --- Faces ---------------------------------------------------------------------------

def load(run, device):
    model = guidance.GuidedUNet().to(device).eval()
    model.load_state_dict(torch.load(Path(run) / "model.pt", map_location=device)["ema"])
    return model


COMBOS = {
    "no label": None,
    "woman\n(all 0)": label(),
    "man": label("Male"),
    "smiling": label("Smiling"),
    "glasses": label("Eyeglasses"),
    "blond": label("Blond_Hair"),
    "black hair": label("Black_Hair"),
    "hat": label("Wearing_Hat"),
    "man, smiling,\nglasses": label("Male", "Smiling", "Eyeglasses"),
}


def attributes(model, device):
    """The same starting noises (rows), asked for different labels (columns), at w = W."""
    noise = torch.randn(4, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    fig, axes = plt.subplots(1, len(COMBOS), figsize=(1.3 * len(COMBOS), 6))
    for ax, (name, c) in zip(axes, COMBOS.items()):
        c = None if c is None else c.expand(len(noise), -1)
        plots.show(ax, guidance.sample(model, c, W, 50, device, x=noise), 1, name)
    plots.save(fig, OUT / "attributes.png")


def strength(model, device):
    """The same noise and label at growing guidance strength w. Two noises per label."""
    ws = [0, 0.5, 1, 2, 4, 8]
    rows = {"smiling": label("Smiling"), "man, glasses": label("Male", "Eyeglasses"),
            "blond, smiling": label("Blond_Hair", "Smiling")}
    noise = torch.randn(2 * len(rows), 3, 64, 64, generator=torch.Generator().manual_seed(2))
    c = torch.stack([v for v in rows.values() for _ in range(2)])  # each label twice, one per noise
    fig, axes = plt.subplots(len(noise), len(ws), figsize=(1.3 * len(ws), 1.4 * len(noise)))
    for j, w in enumerate(ws):
        x = guidance.sample(model, c, w, 50, device, x=noise).cpu()
        for i in range(len(noise)):
            plots.show(axes[i, j], x[i:i + 1], 1, f"w = {w}" if i == 0 else None)
    for i, name in enumerate(rows):
        axes[2 * i, 0].text(-8, 64, name, ha="right", va="center", fontsize=9)
    plots.save(fig, OUT / "strength.png")


def make_all(run=RUN):
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    toy()
    model = load(run, device)
    attributes(model, device)
    strength(model, device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
