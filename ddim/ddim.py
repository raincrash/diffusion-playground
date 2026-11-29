"""DDIM: Song, Meng & Ermon, Denoising Diffusion Implicit Models, 2020.

No new training. DDIM takes the network DDPM already trained and samples from it
differently. At each step it:
  1. predicts the noise, exactly like DDPM
  2. uses it to guess the clean image x0
  3. jumps to an earlier step by mixing that guess with the same predicted noise

With eta = 0 nothing random is added along the way, so the starting noise alone
decides the face, and the jump can skip many steps (1000 -> 50).
"""

import math

import torch

from ddpm.ddpm import T, alpha_bars, predict_x0


def timesteps(steps):
    """Which of the 1000 steps to visit: `steps` of them, evenly spaced, from 999 down to 0."""
    return torch.linspace(T - 1, 0, steps).long().tolist()


@torch.no_grad()
def sample(model, n, steps=50, eta=0.0, device="cpu", size=64, x=None):
    """Eq. 12 of the paper. eta = 0 is DDIM; eta = 1 adds back randomness, like DDPM.
    Pass `x` to start from a given noise instead of a fresh one."""
    x = torch.randn(n, 3, size, size, device=device) if x is None else x.to(device)
    ts = timesteps(steps)
    for i, s in enumerate(ts):
        t = torch.full((len(x),), s, device=device, dtype=torch.long)
        eps = model(x, t)
        x0 = predict_x0(x, t, eps)
        ab = alpha_bars[s].item()
        ab_prev = alpha_bars[ts[i + 1]].item() if i + 1 < len(ts) else 1.0  # after the last step: clean
        sigma = eta * math.sqrt((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev))  # Eq. 16
        noise = torch.randn_like(x) if sigma > 0 else 0
        x = math.sqrt(ab_prev) * x0 + math.sqrt(1 - ab_prev - sigma**2) * eps + sigma * noise
    return x.clamp(-1, 1)
