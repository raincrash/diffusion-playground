"""DDPM: Ho et al. 2020, "Denoising Diffusion Probabilistic Models".

Forward process: blend a clean image x0 with Gaussian noise eps,
    x_t = alpha(t) * x0 + sigma(t) * eps,      alpha^2 + sigma^2 = 1,
from t = 0 (clean) to t = 1 (almost pure noise).

Training: show the network x_t and t, ask it to predict eps (plain MSE).
Sampling: start from noise and walk back to t = 0 in many small random steps.

The paper uses 1000 integer steps with betas from 1e-4 to 0.02. We write the same
schedule in continuous time (t in [0, 1]), which lets DDIM and the distillation
methods use any step grid they like. With 1000 steps it is the paper's sampler.
"""

import torch
import torch.nn.functional as F

BETA_MIN, BETA_MAX = 0.1, 20.0  # = 1000 * (1e-4, 0.02), the paper's linear schedule


def alpha_sigma(t):
    """Signal and noise scales at time t (shape (B,)), returned as (B, 1, 1, 1)."""
    t = t.view(-1, 1, 1, 1)
    alpha_bar = torch.exp(-(BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t**2))
    return alpha_bar.sqrt(), (1 - alpha_bar).sqrt()


def add_noise(x0, t, eps):
    alpha, sigma = alpha_sigma(t)
    return alpha * x0 + sigma * eps


def loss(model, x0):
    t = torch.rand(len(x0), device=x0.device) * (1 - 1e-3) + 1e-3  # skip t ~ 0, where there is no noise
    eps = torch.randn_like(x0)
    return F.mse_loss(model(add_noise(x0, t, eps), t), eps)


def predict_x0(model, x, t, clip=False):
    """Turn the predicted noise into a guess of the clean image. Returns (x0, eps)."""
    alpha, sigma = alpha_sigma(t)
    eps = model(x, t)
    x0 = (x - sigma * eps) / alpha
    return (x0.clamp(-1, 1) if clip else x0), eps


@torch.no_grad()
def sample(model, n, steps=1000, device="cpu", size=64, trace=None):
    """Ancestral sampling: at each step, guess x0, then draw x_s from q(x_s | x_t, x0).
    trace: pass a list to record (t, x_t, predicted x0) at every step, for visualize.py."""
    x = torch.randn(n, 3, size, size, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    for t, s in zip(times[:-1], times[1:]):
        t, s = t.expand(n), s.expand(n)
        x0, _ = predict_x0(model, x, t, clip=True)
        if trace is not None:
            trace.append((t[0].item(), x.cpu(), x0.cpu()))
        ab_t, ab_s = alpha_sigma(t)[0] ** 2, alpha_sigma(s)[0] ** 2
        a_ts = ab_t / ab_s  # how much signal survives from s to t
        mean = (ab_s.sqrt() * (1 - a_ts) * x0 + a_ts.sqrt() * (1 - ab_s) * x) / (1 - ab_t)
        var = (1 - ab_s) / (1 - ab_t) * (1 - a_ts)
        x = mean + var.sqrt() * torch.randn_like(x)  # var is 0 on the last step
    return x
