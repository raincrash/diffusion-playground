"""Step 1 of latent diffusion: train the autoencoder (vae.py) on CelebA faces.

  uv run python -m latent_diffusion.train_vae                  # 50k iterations, ~2 hours on an M5 Pro, writes to runs/latent_diffusion/vae/
  uv run python -m latent_diffusion.train_vae --resume         # continue after stopping (also: --iters to change the length)
  uv run python -m latent_diffusion.train_vae --fake --iters 4 # check the code runs, on random images

Every 2000 iterations it saves the model and a grid of the same 8 faces (top row)
and their reconstructions (bottom row), so you can watch the detail come in.
Then train the diffusion model on its latents: latent_diffusion/train.py.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from latent_diffusion import vae as V
from shared import data, plots

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=50_000)  # ~7-8 it/s: 3.2M faces seen, 16 passes over CelebA
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--out", default="runs/latent_diffusion/vae")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path("runs/fake/vae" if args.fake else args.out)  # --fake never overwrites the real autoencoder
out.mkdir(parents=True, exist_ok=True)

images = data.load(fake=args.fake)
model = V.VAE().to(device)
ema = copy.deepcopy(model).eval().requires_grad_(False)  # a slow-moving average of the weights; the grids, the latents and the figures use this one
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
start = 1
if args.resume:
    ckpt = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    start = ckpt["iter"] + 1
else:
    (out / "log.csv").write_text("iter,loss,l1_per_pixel,kl_per_latent\n")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, training on {device}")

# The faces for the reconstruction grids, picked once with their own generator,
# so drawing the grids never touches the randomness training uses.
grid_faces = images[torch.randint(len(images), (8,), generator=torch.Generator().manual_seed(0))]
grid_faces = grid_faces.permute(0, 3, 1, 2).float().to(device) / 127.5 - 1

tick, last = time.time(), start - 1
for it in range(start, args.iters + 1):
    x = data.get_batch(images, args.batch).to(device)
    with torch.autocast(device, dtype=torch.bfloat16):  # bf16 is ~1.4x faster on Apple GPUs
        loss, rec, kl = V.loss(model, x)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for e, m in zip(ema.parameters(), model.parameters()):
            e.lerp_(m, 0.0005)  # ema = 0.9995 * ema + 0.0005 * model

    if it % 100 == 0 or args.fake:
        print(f"iter {it}  L1 {rec.item():.4f}/pixel  KL {kl.item():.2f}/latent  "
              f"{(it - last) / (time.time() - tick):.2f} it/s", flush=True)
        tick, last = time.time(), it
        with open(out / "log.csv", "a") as f:
            f.write(f"{it},{loss.item():.3f},{rec.item():.5f},{kl.item():.4f}\n")

    if it % 2000 == 0 or it == args.iters:
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "iter": it},
                   out / "model.pt")
        with torch.no_grad():  # reconstruct from the mean of q(z | x): no randomness needed
            rec_faces = ema.decode(ema.encode(grid_faces)[0])
        plots.save_samples(torch.cat([grid_faces, rec_faces]), out / f"recon-{it:06d}.png")
