"""Evaluate every trained model at its step counts, then draw the comparison.

  uv run compare.py            # skips runs already in results/results.json
  uv run compare.py --redo     # re-evaluates everything

Outputs results/fid_vs_steps.png, results/time_vs_steps.png, results/grid.png
and prints the README's results table.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import evaluate
import plots

# (checkpoint, sampler, step counts to try)
SWEEP = [
    ("runs/ddpm/model.pt", "ddpm", [1000, 250, 100]),
    ("runs/ddpm/model.pt", "ddim", [100, 50, 20, 10, 5]),
    ("runs/flow/model.pt", "flow", [100, 50, 20, 10, 5, 2, 1]),
    *[(f"runs/progressive/steps{n}.pt", "progressive", [n]) for n in (32, 16, 8, 4, 2)],
    ("runs/consistency/model.pt", "consistency", [2, 1]),
]
NAMES = {"ddpm": "DDPM", "ddim": "DDIM", "flow": "Flow matching",
         "progressive": "Progressive", "consistency": "Consistency"}


def first_samples(label, n=8):
    """The first n PNGs evaluate.py wrote for this run, as a tensor in [-1, 1]."""
    files = sorted((evaluate.RESULTS / "samples" / label).glob("*.png"))[:n]
    imgs = np.stack([np.asarray(Image.open(f)) for f in files])
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 127.5 - 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--no-fid", action="store_true")
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()

    path = evaluate.RESULTS / "results.json"
    done = {r["label"] for r in json.loads(path.read_text())} if path.exists() and not a.redo else set()
    for ckpt, sampler, steps_list in SWEEP:
        if not Path(ckpt).exists():
            print(f"skip {ckpt}: not trained yet")
            continue
        for steps in steps_list:
            if f"{sampler}-{steps}" not in done:
                evaluate.save_row(evaluate.run(ckpt, sampler, steps, a.n, with_fid=not a.no_fid))

    rows = json.loads(path.read_text()) if path.exists() else []
    curves = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["steps"]):
        curves[r["sampler"]].append(r)

    for key, ylabel, fname in [("fid", "FID-10k (lower is better)", "fid_vs_steps.png"),
                               ("sec_per_image", "seconds per image", "time_vs_steps.png")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for sampler, rs in curves.items():
            pts = [(r["steps"], r[key]) for r in rs if r[key] is not None]
            if pts:
                ax.plot(*zip(*pts), "o-", label=NAMES[sampler])
        ax.set_xscale("log")
        ax.set_yscale("log" if key == "sec_per_image" else "linear")
        ax.set_xlabel("sampling steps")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)
        plots.save(fig, evaluate.RESULTS / fname)

    # One row of samples per method, at its fewest evaluated steps (plus DDPM at 1000).
    picks = [max(curves["ddpm"], key=lambda r: r["steps"])] if curves["ddpm"] else []
    picks += [min(rs, key=lambda r: r["steps"]) for s, rs in curves.items() if s != "ddpm"]
    if picks:
        fig, axes = plt.subplots(len(picks), 1, figsize=(8, 1.15 * len(picks)), squeeze=False)
        for ax, r in zip(axes[:, 0], picks):
            plots.show(ax, first_samples(r["label"]))
            ax.set_ylabel(f"{NAMES[r['sampler']]}\n{r['steps']} step{'s' * (r['steps'] > 1)}", rotation=0, ha="right", va="center")
        plots.save(fig, evaluate.RESULTS / "grid.png")

    print("| Method | Steps | FID-10k | s / image |\n|---|---|---|---|")
    for sampler, rs in curves.items():
        for r in sorted(rs, key=lambda r: -r["steps"]):
            fid = f"{r['fid']:.1f}" if r["fid"] is not None else "–"
            print(f"| {NAMES[sampler]} | {r['steps']} | {fid} | {r['sec_per_image']:.4f} |")


if __name__ == "__main__":
    main()
