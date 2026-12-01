"""Train a DiT on the latent diffusion autoencoder's latents: latent_diffusion/train.py with the UNet swapped out.

  uv run python -m dit.train                  # 80k iterations, writes to runs/dit/
  uv run python -m dit.train --resume         # continue after stopping (also: --iters to change the length)
  uv run python -m dit.train --fake --iters 4 # check the code runs, on random images

Needs the trained autoencoder (runs/latent_diffusion/vae/model.pt). The latents are shared with
latent_diffusion/train.py: whichever runs first encodes every face once into runs/latent_diffusion/latents.pt.
Every 2000 iterations it saves the model and a grid of decoded samples (50 DDIM steps),
always from the same starting noise. At the end it draws the figures in dit/figures/.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from ddpm import ddpm
from dit.dit import CONFIG, DiT
from latent_diffusion import ldm
from latent_diffusion.vae import VAE
from shared import plots

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=80_000)
p.add_argument("--batch", type=int, default=64)  # as latent_diffusion/train.py
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--out", default="runs/dit")
p.add_argument("--latents", default="runs/latent_diffusion/latents.pt")
p.add_argument("--vae", default="runs/latent_diffusion/vae/model.pt")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path("runs/fake/dit" if args.fake else args.out)  # --fake never touches the real run
out.mkdir(parents=True, exist_ok=True)

# --- The frozen autoencoder, and every face encoded once ------------------------------
if args.fake:
    vae = VAE().to(device).eval().requires_grad_(False)  # untrained, only to check the code runs
else:
    vae = ldm.load_vae(args.vae, device)
latents = "runs/fake/latent_diffusion/latents.pt" if args.fake else args.latents
means, stds, scale = ldm.latents(vae, latents, device, args.fake)
print(f"{len(means)} latents of shape {tuple(means.shape[1:])}, scale factor {scale:.4f}")

# --- DDPM on the latents, with a DiT as the network: the same loop as latent_diffusion/train.py ---
model = DiT(**CONFIG).to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)  # a slow-moving average of the weights; we sample from this one
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
start = 1
if args.resume:
    ckpt = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    start = ckpt["iter"] + 1
else:
    (out / "log.csv").write_text("iter,loss\n")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, training on {device}")

# The starting noise for the sample grids, made once with its own generator,
# so drawing the grids never touches the randomness training uses.
grid_noise = torch.randn(8, 3, 16, 16, generator=torch.Generator().manual_seed(0)).to(device)

tick, last = time.time(), start - 1
for it in range(start, args.iters + 1):
    z0 = ldm.get_batch(means, stds, args.batch, scale, device)  # latents play the part of DDPM's images
    with torch.autocast(device, dtype=torch.bfloat16):  # bf16, as in latent_diffusion/train.py
        loss = ddpm.loss(model, z0)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for e, m in zip(ema.parameters(), model.parameters()):
            e.lerp_(m, 0.0005)  # ema = 0.9995 * ema + 0.0005 * model

    if it % 100 == 0 or args.fake:
        print(f"iter {it}  loss {loss.item():.4f}  {(it - last) / (time.time() - tick):.2f} it/s", flush=True)
        tick, last = time.time(), it
        with open(out / "log.csv", "a") as f:
            f.write(f"{it},{loss.item():.5f}\n")

    if it % 2000 == 0 or it == args.iters:
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "iter": it,
                    "scale": scale}, out / "model.pt")
        plots.save_samples(ldm.sample(ema, vae, scale, grid_noise), out / f"samples-{it:06d}.png")

# Done: draw the figures into dit/figures/.
if not args.fake:
    from dit import figures
    figures.make_all(out)
