"""Figures that show what a trained diffusion model can do without retraining.
Saved to editing/figures/ (committed, unlike runs/).

  uv run python -m editing.figures    # needs the trained DDPM: runs/ddpm/model.pt

There is no editing/train.py: everything reuses the DDPM network as it is.
The faces are real CelebA faces at fixed indices (the last ones in the array).
The model was trained on all of CelebA, so it has seen them during training.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from ddim import ddim
from editing import editing
from shared import data, plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
DDPM_RUN = Path("runs/ddpm")


def faces(images, idx, device):
    """Faces at fixed indices, as floats in [-1, 1], shape (n, 3, 64, 64). No random picks, no flips."""
    return (images[idx].permute(0, 3, 1, 2).float() / 127.5 - 1).to(device)


def label_rows(axes, names):
    for ax, name in zip(axes, names):
        ax.text(-8, 32, name, ha="right", va="center", fontsize=9)


def inversion(model, images, device):
    """Real faces -> the noise DDIM inversion finds -> that noise sampled back with DDIM."""
    x0 = faces(images, [-1, -2, -3, -4], device)
    counts = [10, 20, 50, 100]
    noise, recon, err = {}, {}, {}
    for c in counts:
        noise[c] = editing.invert(model, x0, c)
        recon[c] = ddim.sample(model, len(x0), c, 0.0, device, x=noise[c])
        err[c] = (recon[c] - x0).abs().mean().item()
        print(f"inversion, {c} steps: mean abs error {err[c]:.3f}")
    cols = [("real face", x0), ("inverted noise\n(100 steps)", noise[100])]
    cols += [(f"back, {c} steps\nerror {err[c]:.3f}", recon[c]) for c in counts]
    fig, axes = plt.subplots(len(x0), len(cols), figsize=(1.5 * len(cols), 1.6 * len(x0)))
    for j, (title, x) in enumerate(cols):
        for i in range(len(x0)):
            plots.show(axes[i, j], x[i:i + 1], 1, title if i == 0 else None)
    plots.save(fig, OUT / "inversion.png")


def strokes(x, colours=6, iters=10):
    """A crude "painting" of each face: blur it, then repaint every pixel with the nearest
    of a few flat colours (k-means). Stands in for the paper's hand-drawn strokes."""
    blurred = F.interpolate(F.avg_pool2d(x, 8), size=x.shape[-1], mode="bilinear", align_corners=False)
    out = []
    for img in blurred:
        pixels = img.flatten(1).T  # (64*64, 3)
        order = pixels.sum(1).argsort()  # start from colours spread from dark to light
        centres = pixels[order[torch.linspace(0, len(order) - 1, colours).long()]]
        for _ in range(iters):
            nearest = torch.cdist(pixels, centres).argmin(1)
            centres = torch.stack([pixels[nearest == k].mean(0) if (nearest == k).any() else centres[k]
                                   for k in range(colours)])
        out.append(centres[nearest].T.reshape(img.shape))
    return torch.stack(out)


def sdedit(model, images, device):
    """Stroke paintings noised to t0 and denoised: faithful at small t0, realistic at large t0."""
    x0 = faces(images, [-5, -6, -7], device)
    x = strokes(x0)
    t0s = [150, 300, 500, 700, 900]
    outs = {t0: editing.sdedit(model, x, t0, torch.Generator().manual_seed(0)) for t0 in t0s}
    cols = [("real face\n(for reference)", x0), ("stroke input", x)] + [(f"t0 = {t0}", outs[t0]) for t0 in t0s]
    fig, axes = plt.subplots(len(x0), len(cols), figsize=(1.5 * len(cols), 1.6 * len(x0)))
    for j, (title, img) in enumerate(cols):
        for i in range(len(x0)):
            plots.show(axes[i, j], img[i:i + 1], 1, title if i == 0 else None)
    plots.save(fig, OUT / "sdedit.png")


def masks():
    """1 = known pixel, 0 = to fill in."""
    centre = torch.ones(1, 64, 64)
    centre[:, 20:48, 16:48] = 0
    lower = torch.ones(1, 64, 64)
    lower[:, 38:, :] = 0
    eyes = torch.ones(1, 64, 64)
    eyes[:, 22:36, 8:56] = 0
    return {"centre box": centre, "lower half": lower, "eyes": eyes}


def inpainting(model, images, device):
    """The same holes filled with RePaint, without and with resampling."""
    names = list(masks()) * 2  # six faces, each mask twice
    x0 = faces(images, [-8, -9, -10, -11, -12, -13], device)
    m = torch.stack(list(masks().values())).repeat(2, 1, 1, 1).to(device)
    without = editing.inpaint(model, x0, m, resample=1, gen=torch.Generator().manual_seed(0))
    with_ = editing.inpaint(model, x0, m, resample=10, gen=torch.Generator().manual_seed(0))
    shown = m * x0  # unknown pixels set to 0, which shows as grey
    cols = [("original", x0), ("input\n(grey = hole)", shown),
            ("without\nresampling", without), ("with resampling\n(10x, jump 10)", with_)]
    fig, axes = plt.subplots(len(x0), len(cols), figsize=(1.5 * len(cols), 1.6 * len(x0)))
    for j, (title, img) in enumerate(cols):
        for i in range(len(x0)):
            plots.show(axes[i, j], img[i:i + 1], 1, title if i == 0 else None)
    label_rows(axes[:, 0], names)
    plots.save(fig, OUT / "inpainting.png")


def make_all():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device).eval()
    model.load_state_dict(torch.load(DDPM_RUN / "model.pt", map_location=device)["ema"])
    images = data.load()
    inversion(model, images, device)
    sdedit(model, images, device)
    inpainting(model, images, device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
