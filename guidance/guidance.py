"""Classifier-free guidance: Ho & Salimans, "Classifier-Free Diffusion Guidance", 2022.
https://arxiv.org/abs/2207.12598

DDPM with a label. Equation and algorithm numbers refer to the paper.

The idea in three lines:
  1. Give the noise-predicting network a label c ("smiling, glasses, ...") as an extra input.
  2. While training, hide the label 10% of the time, so the same network also learns
     to predict the noise without any label.
  3. When sampling, ask it twice, with and without the label, and push the prediction
     further in the direction the label moved it. The further you push, the stronger the label shows.

Everything else is DDPM: same schedule, same loss, and DDIM's sampler (eta = 0, 50 steps).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ddim.ddim import timesteps
from ddpm.ddpm import T, add_noise, alpha_bars, predict_x0
from shared.unet import Block, UNet, timestep_embedding

# The CelebA attributes the model is told about. All six are easy to see in a 64x64 face,
# and none is rare (Wearing_Hat, the rarest, is still on ~9,700 faces). A label is a
# vector of 0/1, one per attribute, e.g. [0, 1, 1, 0, 0, 0] = a smiling woman with glasses,
# not blond, no black hair, no hat. 0 means "not", not "don't care".
ATTRS = ["Male", "Smiling", "Eyeglasses", "Blond_Hair", "Black_Hair", "Wearing_Hat"]


def label(*names):
    """A label with these attributes on and all others off, e.g. label("Male", "Smiling")."""
    assert all(a in ATTRS for a in names), names
    return torch.tensor([float(a in names) for a in ATTRS])


class GuidedUNet(UNet):
    """The shared UNet, plus a label input.

    The label vector goes through one linear layer and is added to the time embedding,
    so every ResBlock sees "how noisy" and "what to draw" together. A hidden label is
    replaced by its own learned vector, `null`: the paper's c = "nothing" (written ∅)."""

    def __init__(self, n_labels=len(ATTRS)):
        super().__init__()
        t_dim = 4 * self.ch
        self.label = nn.Linear(n_labels, t_dim)
        self.null = nn.Parameter(torch.zeros(t_dim))

    def forward(self, x, t, c=None, drop=None):
        """c: labels (B, n_labels), or None for no label at all.
        drop: bool (B,), True where the label is hidden (replaced by `null`)."""
        t = self.time(timestep_embedding(t, self.ch))
        if c is None:
            t = t + self.null
        else:
            label = self.label(c.float())
            if drop is not None:
                label = torch.where(drop[:, None], self.null.to(label.dtype), label)
            t = t + label
        # From here on, exactly UNet.forward (shared/unet.py).
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            h = layer(h, t) if isinstance(layer, Block) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, t)
        for layer in self.up:
            h = layer(torch.cat([h, hs.pop()], dim=1), t) if isinstance(layer, Block) else layer(h)
        return self.out(h)


# --- Training (Algorithm 1) ---------------------------------------------------------
def loss(model, x0, c, p_uncond=0.1):
    """ddpm.loss with a label, hidden with probability p_uncond (the paper uses 0.1 or 0.2).
    One network learns both eps(x_t, c) and eps(x_t), the unconditional model, for free."""
    t = torch.randint(0, T, (len(x0),), device=x0.device)
    eps = torch.randn_like(x0)
    drop = torch.rand(len(x0), device=x0.device) < p_uncond
    return F.mse_loss(model(add_noise(x0, t, eps), t, c, drop), eps)


# --- Sampling (Algorithm 2, Eq. 6) --------------------------------------------------
@torch.no_grad()
def sample(model, c, w, steps=50, device="cpu", size=64, x=None):
    """DDIM (eta = 0) with the guided noise prediction of Eq. 6:

        eps = (1 + w) * eps(x_t, c) - w * eps(x_t)

    c: labels (n, n_labels), or None for unconditional samples. w: guidance strength,
    0 = plain conditional sampling. Pass `x` to start from a given noise.
    w is the paper's convention. GLIDE, Stable Diffusion and most code write the same thing as
    eps(x_t) + s * (eps(x_t, c) - eps(x_t)) with a "guidance scale" s = 1 + w
    (so Stable Diffusion's default s = 7.5 is w = 6.5 here).
    The loop is ddim.sample (ddim/ddim.py) with eta = 0; only the eps line is new.
    The paper samples with DDPM's random steps; DDIM is used here for speed, as in ddim/."""
    n = len(x) if x is not None else len(c)
    x = torch.randn(n, 3, size, size, device=device) if x is None else x.to(device)
    c = None if c is None else c.to(device)
    ts = timesteps(steps)
    for i, s in enumerate(ts):
        t = torch.full((len(x),), s, device=device, dtype=torch.long)
        # Two separate calls, one per prediction. (One batch of 2n would be a little faster,
        # but rounds slightly differently from a batch of n; this way w = 0 is exactly the
        # conditional model, step for step.)
        eps_u = model(x, t)  # no label: the unconditional prediction eps(x_t)
        if c is None:
            eps = eps_u
        else:
            eps = (1 + w) * model(x, t, c) - w * eps_u  # Eq. 6
        x0 = predict_x0(x, t, eps)
        ab_prev = alpha_bars[ts[i + 1]].item() if i + 1 < len(ts) else 1.0  # after the last step: clean
        x = math.sqrt(ab_prev) * x0 + math.sqrt(1 - ab_prev) * eps
    return x.clamp(-1, 1)
