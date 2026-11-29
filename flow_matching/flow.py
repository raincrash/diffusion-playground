"""Flow matching: Lipman et al., Flow Matching for Generative Modeling, 2022,
and Liu et al., Flow Straight and Fast (rectified flow), 2022.

Same network as DDPM, trained on a different question. Instead of DDPM's curved
noise schedule, a face and its noise are joined by a straight line, and the
network learns which way to move along it.

The papers put noise at t = 0 and the face at t = 1. Here it is flipped, so that
t = 1 is noise like in DDPM (and Stable Diffusion 3).
"""

import torch
import torch.nn.functional as F


def at(t, x):
    """Shape t (one number per image) to broadcast over images like x."""
    return t.view(-1, *[1] * (x.dim() - 1))


def add_noise(x0, t, eps):
    """The straight line from face (t = 0) to noise (t = 1)."""
    return (1 - at(t, x0)) * x0 + at(t, x0) * eps


def loss(model, x0):
    """Random point on the line; the network predicts the velocity along it, noise - face."""
    t = torch.rand(len(x0), device=x0.device)
    eps = torch.randn_like(x0)
    return F.mse_loss(model(add_noise(x0, t, eps), t * 1000), eps - x0)  # t * 1000: same time scale as DDPM


@torch.no_grad()
def sample(model, n, steps=50, device="cpu", size=64, x=None):
    """Start at noise (t = 1) and walk against the predicted velocity in `steps` equal steps (Euler).
    Pass `x` to start from a given noise instead of a fresh one."""
    x = torch.randn(n, 3, size, size, device=device) if x is None else x.to(device)
    ts = torch.linspace(1, 0, steps + 1, device=device)
    for t, t_next in zip(ts[:-1], ts[1:]):
        v = model(x, t.expand(len(x)) * 1000)
        x = x + (t_next - t) * v  # t_next < t: a step back towards the face
    return x.clamp(-1, 1)
