"""Small matplotlib helpers for showing batches of images."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write files, never open windows
import matplotlib.pyplot as plt
import numpy as np


def tile(x, nrow=8):
    """A batch of images in [-1, 1], shape (B, 3, H, W) -> one big image, nrow per row."""
    x = ((x.detach().float().cpu().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).numpy()
    B, H, W, _ = x.shape
    rows = -(-B // nrow)
    out = np.ones((rows * (H + 2), nrow * (W + 2), 3))
    for i, img in enumerate(x):
        r, c = divmod(i, nrow)
        out[r * (H + 2): r * (H + 2) + H, c * (W + 2): c * (W + 2) + W] = img
    return out


def show(ax, x, nrow=8, title=None):
    ax.imshow(tile(x, nrow))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_samples(x, path, nrow=8):
    fig, ax = plt.subplots(figsize=(nrow, -(-len(x) // nrow)))
    show(ax, x, nrow)
    save(fig, path)
