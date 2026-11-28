"""matplotlib helpers. Every picture in this repo goes through here."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open windows
import matplotlib.pyplot as plt
import numpy as np


def to_numpy(x):
    """Images in [-1, 1], shape (B, 3, H, W) -> floats in [0, 1], shape (B, H, W, 3)."""
    return ((x.detach().float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()


def tile(x, nrow=8, pad=2):
    """Lay a batch of images out as one big image, nrow images per row."""
    imgs = to_numpy(x)
    B, H, W, _ = imgs.shape
    rows = -(-B // nrow)
    out = np.ones((rows * (H + pad) + pad, nrow * (W + pad) + pad, 3))
    for i, img in enumerate(imgs):
        r, c = divmod(i, nrow)
        out[pad + r * (H + pad): pad + r * (H + pad) + H, pad + c * (W + pad): pad + c * (W + pad) + W] = img
    return out


def show(ax, x, nrow=8, title=None):
    ax.imshow(tile(x, nrow))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_samples(x, path, title=None, nrow=8):
    rows = -(-len(x) // nrow)
    fig, ax = plt.subplots(figsize=(nrow, rows + (0.3 if title else 0)))
    show(ax, x, nrow, title)
    save(fig, path)


def read_log(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["iter"]) for r in rows], [float(r["loss"]) for r in rows]


def plot_losses(logs, path, title="training loss"):
    """logs: {name: path to a log.csv written by train.py}."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, log in logs.items():
        ax.plot(*read_log(log), label=name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, path)
