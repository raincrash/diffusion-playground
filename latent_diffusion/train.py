"""Step 2 of latent diffusion: train DDPM on the VAE's latents instead of on pixels.

  uv run python -m latent_diffusion.train                  # 80k iterations, ~2 hours on an M5 Pro (pixel DDPM: ~12), writes to runs/latent_diffusion/
  uv run python -m latent_diffusion.train --resume         # continue after stopping (also: --iters to change the length)
  uv run python -m latent_diffusion.train --fake --iters 4 # check the code runs, on random images

Needs the trained autoencoder (latent_diffusion/train_vae.py -> runs/latent_diffusion/vae/model.pt).
The first run encodes every face once and keeps the latents in runs/latent_diffusion/latents.pt,
so training itself never touches the encoder or a single pixel.
Every 2000 iterations it saves the model and a grid of decoded samples (50 DDIM steps),
always from the same starting noise. At the end it draws the figures in latent_diffusion/figures/.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from ddpm import ddpm
from latent_diffusion import ldm
from latent_diffusion.vae import VAE
from shared import data, plots
from shared.unet import UNet

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=80_000)
p.add_argument("--batch", type=int, default=64)  # as pixel DDPM; 128 measured only ~1.2x more latents per second
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--out", default="runs/latent_diffusion")
p.add_argument("--vae", default="runs/latent_diffusion/vae/model.pt")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path("runs/fake/latent_diffusion" if args.fake else args.out)  # --fake never touches the real run
out.mkdir(parents=True, exist_ok=True)

# --- The frozen autoencoder, and every face encoded once ------------------------------
if args.fake:
    vae = VAE().to(device).eval().requires_grad_(False)  # untrained, only to check the code runs
else:
    vae = ldm.load_vae(args.vae, device)
if (out / "latents.pt").exists():
    saved = torch.load(out / "latents.pt")  # delete this file if you retrain the VAE
    means, stds, scale = saved["means"], saved["stds"], saved["scale"]
else:
    print("encoding every face (and its mirror image) once...")
    means, stds = ldm.encode_all(vae, data.load(fake=args.fake), device)
    # The scale factor, from the first 10,000 latents (the paper uses the first batch).
    m, s = means[:10_000].float(), stds[:10_000].float()
    scale = ldm.scale_factor(m + s * torch.randn(m.shape, generator=torch.Generator().manual_seed(0)))
    torch.save({"means": means, "stds": stds, "scale": scale}, out / "latents.pt")
print(f"{len(means)} latents of shape {tuple(means.shape[1:])}, scale factor {scale:.4f}")

# --- DDPM on the latents: the same loop as ddpm/train.py --------------------------------
model = UNet(**ldm.UNET).to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)  # eval: no dropout when sampling; a slow-moving average of the weights; we sample from this one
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
    with torch.autocast(device, dtype=torch.bfloat16):  # bf16 is ~1.4x faster on Apple GPUs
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

# Done: draw the figures that explain latent diffusion into latent_diffusion/figures/.
if not args.fake:
    from latent_diffusion import figures
    figures.make_all()
