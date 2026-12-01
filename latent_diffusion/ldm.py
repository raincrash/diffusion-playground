"""Latent diffusion: Rombach, Blattmann, Lorenz, Esser & Ommer 2021,
"High-Resolution Image Synthesis with Latent Diffusion Models". https://arxiv.org/abs/2112.10752

The idea in three lines:
  1. Train an autoencoder once (vae.py): face x (3 x 64 x 64) <-> latent z (3 x 16 x 16).
  2. Train DDPM on z instead of x: same schedule, same loss, a smaller UNet (16 x 16 inputs).
  3. Generate: DDIM turns noise into a latent z, the decoder turns z into a face.

Everything diffusion-related is imported from ddpm/ and ddim/. What is new here is
the scale factor and a DDIM loop that does not clip to [-1, 1] (latents are not pixels).
"""

import math
from pathlib import Path

import torch

from ddim.ddim import timesteps
from ddpm.ddpm import alpha_bars, predict_x0
from latent_diffusion.vae import VAE
from shared import data

UNET = dict(mults=(1, 2, 2), attn_res=(16, 8), size=16)  # UNet(**UNET): 16x16 -> 8x8 -> 4x4, 6.6M parameters


def load_vae(path, device):
    vae = VAE().to(device).eval().requires_grad_(False)
    vae.load_state_dict(torch.load(path, map_location=device)["ema"])
    return vae


def scale_factor(z):
    """1 / std of the latents (the paper's Appendix D.1; `scale_by_std` in its code).

    DDPM's schedule was designed for data with about unit variance: at step t the
    image is sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps. If the latents had std 5,
    the "noise" would be small next to them for far longer, and pure noise at t = 999
    would not look like a latent at the start of sampling. Dividing by their std makes
    the signal-to-noise ratio at every step what it was for pixels."""
    return 1 / z.flatten().std().item()


@torch.no_grad()
def encode_all(vae, images, device, batch=512):
    """Mean and std of q(z | x) for every face and for its mirror image (the flip augmentation),
    stored once, so training never runs the encoder. Shapes (2N, 3, 16, 16), float16."""
    means, stds = [], []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
        for xx in (x, x.flip(-1)):
            mean, logvar = vae.encode(xx)
            means.append(mean.half().cpu())
            stds.append((0.5 * logvar).exp().half().cpu())
    # order: [batch0, batch0 mirrored, batch1, ...]; training draws random batches, so the order only matters for the scale factor's first 10,000
    return torch.cat(means), torch.cat(stds)


def latents(vae, path, device, fake=False):
    """Every face encoded once, kept in `path` so later runs (and dit/) skip the encoder.
    Returns means, stds (as in encode_all) and the scale factor. Delete the file if you retrain the VAE."""
    path = Path(path)
    if path.exists():
        saved = torch.load(path)
        return saved["means"], saved["stds"], saved["scale"]
    print("encoding every face (and its mirror image) once...")
    means, stds = encode_all(vae, data.load(fake=fake), device)
    # The scale factor, from the first 10,000 latents (the paper uses the first batch).
    m, s = means[:10_000].float(), stds[:10_000].float()
    scale = scale_factor(m + s * torch.randn(m.shape, generator=torch.Generator().manual_seed(0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"means": means, "stds": stds, "scale": scale}, path)
    return means, stds, scale


def get_batch(means, stds, n, scale, device):
    """n random latents, z ~ q(z | x) (a sample, as in the paper's code, not the mean), times the scale factor."""
    i = torch.randint(len(means), (n,))
    mean, std = means[i].float().to(device), stds[i].float().to(device)
    return (mean + std * torch.randn_like(mean)) * scale  # the reparameterisation of vae.sample_z


@torch.no_grad()
def ddim_latents(model, z, steps=50, trace=None):
    """DDIM with eta = 0 (Eq. 12 of the DDIM paper), starting from the noise z (n, 3, 16, 16).

    The same as ddim.sample, except the end result is not clipped to [-1, 1]: that clip
    is right for pixels, but scaled latents have std 1 and often go past 1.
    trace: pass a list to record (t, z_t, guess of z0) at every step, for the figures."""
    ts = timesteps(steps)
    for i, s in enumerate(ts):
        t = torch.full((len(z),), s, device=z.device, dtype=torch.long)
        eps = model(z, t)
        x0 = predict_x0(z, t, eps)
        if trace is not None:
            trace.append((s, z.cpu(), x0.cpu()))
        ab_prev = alpha_bars[ts[i + 1]].item() if i + 1 < len(ts) else 1.0
        z = math.sqrt(ab_prev) * x0 + math.sqrt(1 - ab_prev) * eps
    return z


@torch.no_grad()
def sample(model, vae, scale, noise, steps=50):
    """Noise (n, 3, 16, 16) -> latent (DDIM) -> undo the scale factor -> face (decoder)."""
    return vae.decode(ddim_latents(model, noise, steps) / scale).clamp(-1, 1)
