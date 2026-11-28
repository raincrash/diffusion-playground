"""DDIM: Song et al. 2020, "Denoising Diffusion Implicit Models".

No training: it reuses a DDPM model. The difference is the sampler.

DDPM adds fresh noise at every step. DDIM instead reuses the noise the model
predicted: guess x0 and eps at time t, then put them back together at the
earlier time s,
    x_s = alpha(s) * x0 + sigma(s) * eps.
That makes sampling deterministic (the same starting noise gives the same face)
and lets it take big jumps, so 10-50 steps give results close to 1000 DDPM steps.

`step` is also the building block of both distillation methods.
"""

import torch

from ddpm import alpha_sigma, predict_x0


def step(model, x, t, s, clip=False):
    """One deterministic step from time t to an earlier time s (both shape (B,))."""
    x0, eps = predict_x0(model, x, t, clip)
    alpha_s, sigma_s = alpha_sigma(s)
    return alpha_s * x0 + sigma_s * eps


@torch.no_grad()
def sample(model, n, steps=50, device="cpu", size=64, trace=None):
    """Deterministic: the same starting noise always gives the same image.
    trace: pass a list to record (t, x_t, predicted x0) at every step, for visualize.py."""
    x = torch.randn(n, 3, size, size, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    for t, s in zip(times[:-1], times[1:]):
        x0, eps = predict_x0(model, x, t.expand(n), clip=True)  # = step(), spelled out to expose x0
        if trace is not None:
            trace.append((t.item(), x.cpu(), x0.cpu()))
        alpha_s, sigma_s = alpha_sigma(s.expand(n))
        x = alpha_s * x0 + sigma_s * eps
    return x
