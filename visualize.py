"""Figures for understanding what each method does. All matplotlib, saved to results/figures/.

  uv run visualize.py schedule       # how much signal vs noise at each t (no model needed)
  uv run visualize.py forward        # a real face being noised, DDPM vs flow matching (no model needed)
  uv run visualize.py trajectory --ckpt runs/ddpm/model.pt --sampler ddim --steps 20
                                     # noisy x_t and the model's x0 guess at every step
  uv run visualize.py steps --ckpt runs/ddpm/model.pt --sampler ddim --steps 1,2,5,10,50
                                     # same starting noise, different step counts
  uv run visualize.py losses         # every training curve in runs/
  uv run visualize.py progress       # same noise at every checkpoint: faces appearing during training
  uv run visualize.py all            # everything that the trained checkpoints allow
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import data
import evaluate
import plots
from ddpm import alpha_sigma
from utils import device, load_model

OUT = Path("results/figures")
TIMES = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]


def schedule():
    """DDPM and flow matching blend image and noise differently over t."""
    t = torch.linspace(0, 1, 500)
    a_ddpm, s_ddpm = (v.flatten() for v in alpha_sigma(t))
    a_flow, s_flow = 1 - t, t

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(t, a_ddpm, "C0", label="DDPM alpha (signal)")
    ax1.plot(t, s_ddpm, "C0--", label="DDPM sigma (noise)")
    ax1.plot(t, a_flow, "C1", label="flow 1 - t (signal)")
    ax1.plot(t, s_flow, "C1--", label="flow t (noise)")
    ax1.set_xlabel("t")
    ax1.set_title("x_t = signal * x0 + noise * eps")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    inner = slice(1, -1)  # log SNR is infinite at the ends
    ax2.plot(t[inner], (2 * torch.log(a_ddpm / s_ddpm))[inner], "C0", label="DDPM")
    ax2.plot(t[inner], (2 * torch.log(a_flow / s_flow))[inner], "C1", label="flow matching")
    ax2.set_xlabel("t")
    ax2.set_ylabel("log SNR = log(signal² / noise²)")
    ax2.set_title("signal-to-noise ratio")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    plots.save(fig, OUT / "schedule.png")


def real_faces(n, seed=0):
    faces = np.load(data.ARRAY, mmap_mode="r")
    idx = np.sort(np.random.default_rng(seed).choice(len(faces), n, replace=False))
    return torch.from_numpy(np.array(faces[idx])).permute(0, 3, 1, 2).float() / 127.5 - 1


def forward():
    """The forward process on real faces: same noise, two ways of blending it in."""
    x0 = real_faces(2)
    torch.manual_seed(0)
    eps = torch.randn_like(x0)
    fig, axes = plt.subplots(2 * len(x0), len(TIMES), figsize=(1.3 * len(TIMES), 2.8 * len(x0)))
    for i in range(len(x0)):
        for j, t in enumerate(TIMES):
            alpha, sigma = (v.flatten()[0] for v in alpha_sigma(torch.tensor([t])))
            rows = [("DDPM", alpha * x0[i] + sigma * eps[i]), ("flow", (1 - t) * x0[i] + t * eps[i])]
            for k, (name, x) in enumerate(rows):
                ax = axes[2 * i + k, j]
                plots.show(ax, x[None], 1, f"t = {t}" if i == 0 and k == 0 else None)
                if j == 0:
                    ax.set_ylabel(name, fontsize=9)
    fig.suptitle("forward process: x0 (left) to noise (right)")
    plots.save(fig, OUT / "forward.png")


def trajectory(ckpt, sampler, steps, n=3, columns=8):
    """At each step: the current noisy x_t (top) and what the model thinks x0 is (bottom)."""
    dev = device()
    model, _ = load_model(ckpt, dev)
    trace = []
    torch.manual_seed(0)
    final = evaluate.SAMPLERS[sampler](model, n, steps, dev, trace=trace)
    picks = sorted(set(np.linspace(0, len(trace) - 1, min(columns, len(trace))).round().astype(int)))

    fig, axes = plt.subplots(2 * n, len(picks) + 1, figsize=(1.3 * (len(picks) + 1), 2.8 * n), squeeze=False)
    for i in range(n):
        for j, k in enumerate(picks):
            t, x_t, x0 = trace[k]
            plots.show(axes[2 * i, j], x_t[i:i + 1], 1, f"step {k + 1}\nt = {t:.2f}" if i == 0 else None)
            plots.show(axes[2 * i + 1, j], x0[i:i + 1], 1)
        plots.show(axes[2 * i, -1], final[i:i + 1], 1, "output" if i == 0 else None)
        axes[2 * i + 1, -1].axis("off")
        axes[2 * i, 0].set_ylabel("x_t", fontsize=9)
        axes[2 * i + 1, 0].set_ylabel("x0 guess", fontsize=9)
    fig.suptitle(f"{sampler}, {steps} steps ({Path(ckpt).parent.name})")
    plots.save(fig, OUT / f"trajectory-{sampler}-{steps}.png")


def steps_figure(ckpt, sampler, steps_list, n=8):
    """Same starting noise at every step count: deterministic samplers keep the same face."""
    dev = device()
    model, _ = load_model(ckpt, dev)
    fig, axes = plt.subplots(len(steps_list), 1, figsize=(n, 1.15 * len(steps_list)), squeeze=False)
    for ax, steps in zip(axes[:, 0], steps_list):
        torch.manual_seed(0)
        plots.show(ax, evaluate.SAMPLERS[sampler](model, n, steps, dev), n)
        ax.set_ylabel(f"{steps} step{'s' * (steps > 1)}", rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(f"{sampler}: same noise, different step counts")
    plots.save(fig, OUT / f"steps-{sampler}.png")


def losses():
    """One panel per method; progressive gets one curve per round."""
    runs = {d.name: sorted(d.glob("*-log.csv")) for d in sorted(Path("runs").glob("*")) if d.is_dir()}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        print("no training logs in runs/ yet")
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 3.3), squeeze=False)
    for ax, (name, logs) in zip(axes[0], runs.items()):
        for log in logs:
            ax.plot(*plots.read_log(log), label=log.name.removesuffix("-log.csv"))
        ax.set_title(name)
        ax.set_xlabel("iteration")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        if len(logs) > 1:
            ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("loss")
    plots.save(fig, OUT / "losses.png")


def progress(rows=8):
    """Previews from train.py use the same starting noise at every save, so each column
    follows one face as the network learns. Progressive also gets one row per round."""
    for path in sorted(Path("runs").glob("*/*-previews.pt")):
        run, name = path.parent.name, path.name.removesuffix("-previews.pt")
        previews = torch.load(path)
        iters = sorted(previews)
        picks = sorted({iters[round(i)] for i in np.linspace(0, len(iters) - 1, min(rows, len(iters)))})
        fig, axes = plt.subplots(len(picks), 1, figsize=(8, 1.15 * len(picks)), squeeze=False)
        for ax, it in zip(axes[:, 0], picks):
            plots.show(ax, previews[it][:8].float(), 8)
            ax.set_ylabel(f"iter {it}", rotation=0, ha="right", va="center", fontsize=9)
        fig.suptitle(f"{run} ({name}): same noise, through training")
        plots.save(fig, OUT / f"progress-{run}-{name}.png")

    rounds = sorted(Path("runs/progressive").glob("steps*-previews.pt"),
                    key=lambda p: -int(p.name.removeprefix("steps").removesuffix("-previews.pt")))
    if rounds:
        fig, axes = plt.subplots(len(rounds), 1, figsize=(8, 1.15 * len(rounds)), squeeze=False)
        for ax, path in zip(axes[:, 0], rounds):
            previews = torch.load(path)
            plots.show(ax, previews[max(previews)][:8].float(), 8)
            n = int(path.name.removeprefix("steps").removesuffix("-previews.pt"))
            ax.set_ylabel(f"{n} step{'s' * (n > 1)}", rotation=0, ha="right", va="center", fontsize=9)
        fig.suptitle("progressive distillation: each round halves the steps (same noise)")
        plots.save(fig, OUT / "progressive-rounds.png")


def everything():
    schedule()
    forward()
    losses()
    progress()
    found = {
        "runs/ddpm/model.pt": [("ddpm", 1000), ("ddim", 20)],
        "runs/flow/model.pt": [("flow", 20)],
        "runs/progressive/steps4.pt": [("progressive", 4)],
        "runs/consistency/model.pt": [("consistency", 2)],
    }
    for ckpt, runs in found.items():
        if Path(ckpt).exists():
            for sampler, steps in runs:
                trajectory(ckpt, sampler, steps)
    if Path("runs/ddpm/model.pt").exists():
        steps_figure("runs/ddpm/model.pt", "ddim", [1, 2, 5, 10, 20, 50, 100])
    if Path("runs/flow/model.pt").exists():
        steps_figure("runs/flow/model.pt", "flow", [1, 2, 5, 10, 20, 50, 100])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("figure", choices=["schedule", "forward", "trajectory", "steps", "losses", "progress", "all"])
    p.add_argument("--ckpt")
    p.add_argument("--sampler", choices=evaluate.SAMPLERS)
    p.add_argument("--steps", default="20", help="an int, or a comma list for `steps`")
    a = p.parse_args()
    if a.figure == "trajectory":
        trajectory(a.ckpt, a.sampler, int(a.steps))
    elif a.figure == "steps":
        steps_figure(a.ckpt, a.sampler, [int(s) for s in a.steps.split(",")])
    else:
        {"schedule": schedule, "forward": forward, "losses": losses, "progress": progress,
         "all": everything}[a.figure]()
    print(f"figures in {OUT}/")
