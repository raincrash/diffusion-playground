"""Figures that show what latent diffusion changes. Saved to latent_diffusion/figures/ (committed, unlike runs/).

  uv run python -m latent_diffusion.figures    # train.py also runs this when it finishes

autoencoder.png only needs the VAE (runs/latent_diffusion/vae/model.pt). The rest need the
latent DDPM (runs/latent_diffusion/model.pt), and compare.png also the pixel DDPM (runs/ddpm/model.pt).
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ddim import ddim
from latent_diffusion import ldm
from shared import data, plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/latent_diffusion")
DDPM_RUN = Path("runs/ddpm")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def as_image(z):
    """Show a scaled latent (std about 1) as a picture: its 3 channels as red, green, blue.
    Dividing by 2.5 maps most values into [-1, 1]; plots.tile clips the rest."""
    return z / 2.5


def autoencoder(vae, scale, images, device):
    """Face -> latent -> reconstruction, for a few faces: what the diffusion model sees instead of pixels."""
    g = torch.Generator().manual_seed(0)
    x = images[torch.randint(len(images), (8,), generator=g)].permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
    with torch.no_grad():
        mean, _ = vae.encode(x)
        rec = vae.decode(mean)
    fig, axes = plt.subplots(3, 1, figsize=(10, 4.4))
    plots.show(axes[0], x, 8, "face: 3 x 64 x 64 = 12,288 numbers")
    plots.show(axes[1], as_image(mean * scale), 8, "latent (its 3 channels as RGB): 3 x 16 x 16 = 768 numbers")
    plots.show(axes[2], rec, 8, f"decoded back: mean error {(rec.clamp(-1, 1) - x).abs().mean() * 127.5:.1f} / 255 per pixel")
    plots.save(fig, OUT / "autoencoder.png")


def samples(model, vae, scale, device):
    noise = torch.randn(32, 3, 16, 16, generator=torch.Generator().manual_seed(1)).to(device)
    plots.save_samples(ldm.sample(model, vae, scale, noise), OUT / "samples.png")


def compare(model, vae, scale, device, steps=50, n=16):
    """The same DDIM sampler, the same number of steps: pixel DDPM (64 x 64) against latent DDPM (16 x 16)."""
    pixel = UNet().to(device).eval()
    pixel.load_state_dict(torch.load(DDPM_RUN / "model.pt", map_location=device)["ema"])
    g = torch.Generator().manual_seed(2)
    noise_px, noise_z = torch.randn(n, 3, 64, 64, generator=g).to(device), torch.randn(n, 3, 16, 16, generator=g).to(device)
    ldm.sample(model, vae, scale, noise_z[:2], 2)  # warm-up, so the first timing isn't compile time
    ddim.sample(pixel, 2, 2, 0.0, device, x=noise_px[:2])
    sync(device)
    tick = time.time()
    x_px = ddim.sample(pixel, n, steps, 0.0, device, x=noise_px)
    sync(device)
    t_px, tick = time.time() - tick, time.time()
    x_ld = ldm.sample(model, vae, scale, noise_z, steps)
    sync(device)
    t_ld = time.time() - tick
    m = lambda net: sum(p.numel() for p in net.parameters()) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9))
    plots.show(axes[0], x_px, 8, f"pixel DDPM ({m(pixel):.1f}M), {steps} DDIM steps: {1000 * t_px / n:.0f} ms per face")
    plots.show(axes[1], x_ld, 8, f"latent DDPM ({m(model):.1f}M + {m(vae.decoder):.1f}M decoder), "
                                 f"{steps} DDIM steps: {1000 * t_ld / n:.0f} ms per face")
    plots.save(fig, OUT / "compare.png")
    print(f"pixel {t_px / n * 1000:.1f} ms/face, latent {t_ld / n * 1000:.1f} ms/face (batch of {n}, {steps} steps)")


def denoising(model, vae, scale, device):
    """Generating in latent space: the latent z_t and the network's guess of z0, each shown as a
    latent and decoded into a face. Only the last row is ever decoded when sampling normally."""
    noise = torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(3)).to(device)
    trace = []
    ldm.ddim_latents(model, noise, 50, trace)
    picks = [trace[i] for i in (0, 5, 10, 15, 20, 25, 30, 35, 40, 49)]
    z_t = torch.cat([z for _, z, _ in picks])
    z0 = torch.cat([g for _, _, g in picks])
    with torch.no_grad():
        dec = lambda z: vae.decode(z.to(device) / scale).clamp(-1, 1).cpu()
        rows = [(as_image(z_t), "z_t (latent being generated)"), (dec(z_t), "z_t decoded"),
                (as_image(z0), "guess of z0"), (dec(z0), "guess of z0 decoded")]
    fig, axes = plt.subplots(4, 1, figsize=(11, 5.6))
    for ax, (x, title) in zip(axes, rows):
        plots.show(ax, x, len(picks), title)
    for j, (s, _, _) in enumerate(picks):
        axes[-1].text(j * 66 + 32, 68, f"t = {s}", ha="center", va="top", fontsize=8)  # tiles are 64 + 2 px apart
    plots.save(fig, OUT / "denoising.png")


def make_all():
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    vae = ldm.load_vae(RUN / "vae" / "model.pt", device)
    ckpt = torch.load(RUN / "model.pt", map_location=device)
    model = UNet(**ldm.UNET).to(device).eval()
    model.load_state_dict(ckpt["ema"])
    scale = ckpt["scale"]
    autoencoder(vae, scale, data.load(), device)
    samples(model, vae, scale, device)
    compare(model, vae, scale, device)
    denoising(model, vae, scale, device)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
