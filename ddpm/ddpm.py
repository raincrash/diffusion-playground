"""DDPM: Ho, Jain & Abbeel 2020, "Denoising Diffusion Probabilistic Models".
https://arxiv.org/abs/2006.11239

Written to match the paper line by line. Equation and algorithm numbers refer to it.

The idea in three lines:
  1. Forward process: destroy an image by adding a little Gaussian noise, 1000 times.
  2. Train a network to look at a noisy image and say which noise was added.
  3. Generate: start from pure noise and remove the predicted noise, 1000 times.
"""

import torch
import torch.nn.functional as F

# --- The noise schedule (Section 4) -------------------------------------------------
# At step t a fraction beta_t of fresh noise is mixed in. Small at first, larger later.
T = 1000
betas = torch.linspace(1e-4, 0.02, T)       # beta_1 .. beta_T, the paper's linear schedule
alphas = 1 - betas                           # alpha_t = 1 - beta_t
alpha_bars = torch.cumprod(alphas, dim=0)    # alpha_bar_t = alpha_1 * ... * alpha_t


def at(values, t):
    """Pick values[t] for every image in the batch, shaped to broadcast over images."""
    return values.to(t.device)[t].view(-1, 1, 1, 1)


# --- Forward process (Eq. 4) ------------------------------------------------------
def add_noise(x0, t, eps):
    """Jump straight to step t:  x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps.

    No need to add noise 1000 times one by one: the sum of many small Gaussian
    steps is one Gaussian, so any x_t can be made in one go. This is what makes
    training cheap."""
    ab = at(alpha_bars, t)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


# --- Training (Algorithm 1) ---------------------------------------------------------
def loss(model, x0):
    """Pick a random step, noise the images to it, ask the network for the noise."""
    t = torch.randint(0, T, (len(x0),), device=x0.device)
    eps = torch.randn_like(x0)
    return F.mse_loss(model(add_noise(x0, t, eps), t), eps)


def predict_x0(x_t, t, eps):
    """Undo Eq. 4 with the predicted noise: the network's current guess of the clean image."""
    ab = at(alpha_bars, t)
    return (x_t - (1 - ab).sqrt() * eps) / ab.sqrt()


# --- Sampling (Algorithm 2) ---------------------------------------------------------
@torch.no_grad()
def sample(model, n, device="cpu", size=64, trace=None, x=None):
    """Start from pure noise x_T and take 1000 small denoising steps.

    Each step removes a bit of the predicted noise, then adds back a little fresh
    noise (sigma_t * z) except on the very last step.
    trace: pass a list to record (t, x_t, guess of x0) at every step, for the figures."""
    x = torch.randn(n, 3, size, size, device=device) if x is None else x.to(device)
    for i in reversed(range(T)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        eps = model(x, t)
        if trace is not None:
            trace.append((i, x.cpu(), predict_x0(x, t, eps).clamp(-1, 1).cpu()))
        z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        sigma = at(betas, t).sqrt()  # the paper's choice sigma_t^2 = beta_t
        x = (x - at(betas, t) / (1 - at(alpha_bars, t)).sqrt() * eps) / at(alphas, t).sqrt() + sigma * z
    return x.clamp(-1, 1)
