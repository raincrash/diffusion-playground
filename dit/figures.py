"""Figures that compare DiT with the latent UNet. Saved to dit/figures/ (committed, unlike runs/).

  uv run python -m dit.figures    # train.py also runs this when it finishes

Needs the DiT (runs/dit/model.pt), the latent diffusion autoencoder and UNet (runs/latent_diffusion/),
and both training logs for loss.png.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from dit.dit import CONFIG, DiT
from latent_diffusion import ldm
from shared import data, plots
from shared.unet import UNet

OUT = Path(__file__).parent / "figures"
RUN = Path("runs/dit")
LDM_RUN = Path("runs/latent_diffusion")


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def patches(vae, scale, images, device):
    """What the transformer sees: a face, its latent, and the latent cut into 2x2 patches (tokens)."""
    x = images[torch.randint(len(images), (1,), generator=torch.Generator().manual_seed(0))]
    x = x.permute(0, 3, 1, 2).float().to(device) / 127.5 - 1
    with torch.no_grad():
        z = vae.encode(x)[0] * scale
    latent = plots.tile(z / 2.5, 1)  # the 3 channels as RGB, as in latent_diffusion/figures.py
    p, n = CONFIG["patch"], CONFIG["size"] // CONFIG["patch"]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    axes[0].imshow(plots.tile(x, 1))
    axes[0].set_title("face, 3 x 64 x 64", fontsize=9)
    axes[1].imshow(latent)
    axes[1].set_title("latent, 3 x 16 x 16", fontsize=9)
    axes[2].imshow(latent)
    for k in range(1, n):  # grid lines between the patches
        axes[2].axhline(k * p - 0.5, color="w", lw=1)
        axes[2].axvline(k * p - 0.5, color="w", lw=1)
    axes[2].set_title(f"{n * n} tokens of {p} x {p} x 3 = {p * p * 3} numbers", fontsize=9)
    for ax in axes:
        ax.axis("off")
    plots.save(fig, OUT / "patches.png")


def samples(model, vae, scale, device):
    noise = torch.randn(32, 3, 16, 16, generator=torch.Generator().manual_seed(1)).to(device)
    plots.save_samples(ldm.sample(model, vae, scale, noise), OUT / "samples.png")


def compare(dit, unet, vae, scales, device, steps=50, n=8):
    """The same noise through the latent UNet and through DiT, 50 DDIM steps each, then decoded.
    scales: each network's own scale factor (the same unless the latents were re-encoded)."""
    noise = torch.randn(n, 3, 16, 16, generator=torch.Generator().manual_seed(2)).to(device)
    out, ms = {}, {}
    for name, net in (("UNet", unet), ("DiT", dit)):
        scale = scales[name]
        ldm.sample(net, vae, scale, noise[:2], 2)  # warm-up, so the timing isn't compile time
        sync(device)
        tick = time.time()
        out[name] = ldm.sample(net, vae, scale, noise, steps)
        sync(device)
        ms[name] = 1000 * (time.time() - tick) / n
    m = lambda net: sum(p.numel() for p in net.parameters()) / 1e6
    fig, axes = plt.subplots(2, 1, figsize=(8, 2.6))
    for ax, (name, net) in zip(axes, (("UNet", unet), ("DiT", dit))):
        plots.show(ax, out[name], n, f"{name} ({m(net):.1f}M): {ms[name]:.0f} ms per face, decoder included")
    plots.save(fig, OUT / "compare.png")
    print(f"UNet {ms['UNet']:.1f} ms/face, DiT {ms['DiT']:.1f} ms/face (batch of {n}, {steps} steps)")


def loss(run):
    """Training loss of both networks on the same latents, averaged over 50 log points (5000 iterations)."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, path in (("UNet", LDM_RUN), ("DiT", run)):
        rows = [line.split(",") for line in (path / "log.csv").read_text().split()[1:]]
        its = torch.tensor([float(r[0]) for r in rows])
        ls = torch.tensor([float(r[1]) for r in rows])
        k = 50
        ax.plot(its[k - 1:], ls.unfold(0, k, 1).mean(1), label=name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (moving average)")
    ax.legend()
    ax.grid(alpha=0.3)
    plots.save(fig, OUT / "loss.png")


def make_all(run=RUN):
    run = Path(run)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    vae = ldm.load_vae(LDM_RUN / "vae" / "model.pt", device)
    ckpt = torch.load(run / "model.pt", map_location=device)
    dit = DiT(**CONFIG).to(device).eval()
    dit.load_state_dict(ckpt["ema"])
    unet = UNet(**ldm.UNET).to(device).eval()
    unet_ckpt = torch.load(LDM_RUN / "model.pt", map_location=device)
    unet.load_state_dict(unet_ckpt["ema"])
    scale = ckpt["scale"]
    patches(vae, scale, data.load(), device)
    samples(dit, vae, scale, device)
    compare(dit, unet, vae, {"UNet": unet_ckpt["scale"], "DiT": scale}, device)
    loss(run)
    print(f"figures in {OUT}/")


if __name__ == "__main__":
    make_all()
