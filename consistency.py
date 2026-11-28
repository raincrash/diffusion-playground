"""Consistency distillation: Song et al. 2023, "Consistency Models".

A deterministic sampler (DDIM) maps every point on a trajectory to the same
final image. A consistency model learns that map directly: f(x_t, t) = x0 for
ANY t on the trajectory, so one evaluation at t = 1 gives an image.

We use f(x, t) = the x0 guess from the model's noise prediction. At t = 0
there is no noise (alpha = 1, sigma = 0), so f(x, 0) = x, which is the
boundary condition the paper needs.

Training ("self-consistency"): take two neighbouring times s < t on a grid of
N steps, noise a real image to t, move it to s with one TEACHER DDIM step,
and make the student's answer at t match a slowly-updated (EMA) copy of the
student at s. Errors are pinned at t = 0 and spread outward step by step.
(The paper uses an LPIPS loss; plain MSE keeps this simpler.)

Multistep sampling: predict x0, re-noise it to an earlier time, predict again.
"""

import torch
import torch.nn.functional as F

import ddim
from ddpm import alpha_sigma, predict_x0


def f(model, x, t):
    return predict_x0(model, x, t)[0]


def loss(student, target, teacher, x0, n_steps):
    """target: EMA copy of the student. teacher: the DDPM model."""
    B, dev = len(x0), x0.device
    n = torch.randint(0, n_steps, (B,), device=dev)
    t, s = (n + 1) / n_steps, n / n_steps

    alpha_t, sigma_t = alpha_sigma(t)
    x_t = alpha_t * x0 + sigma_t * torch.randn_like(x0)

    with torch.no_grad():
        x_s = ddim.step(teacher, x_t, t, s)
        y = f(target, x_s, s)

    return F.mse_loss(f(student, x_t, t), y)


@torch.no_grad()
def sample(model, n, steps=1, device="cpu", size=64, trace=None):
    """One model call per step; between steps, re-noise the guess to an earlier time.
    trace: pass a list to record (t, x_t, predicted x0) at every step, for visualize.py."""
    x = torch.randn(n, 3, size, size, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)[:-1]  # steps=2 -> [1.0, 0.5]
    for i, t in enumerate(times):
        t = t.expand(n)
        if i > 0:  # re-noise the previous guess to time t
            alpha, sigma = alpha_sigma(t)
            x = alpha * x0 + sigma * torch.randn_like(x0)
        x0 = f(model, x, t).clamp(-1, 1)
        if trace is not None:
            trace.append((t[0].item(), x.cpu(), x0.cpu()))
    return x0
