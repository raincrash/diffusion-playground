"""Train a DDPM on CelebA faces.

  uv run python -m ddpm.train                  # 80k iterations, ~12 hours on an M5 Pro, writes to runs/ddpm/
  uv run python -m ddpm.train --resume         # continue after stopping (also: --iters to change the length)
  uv run python -m ddpm.train --fake --iters 4 # check the code runs, on random images

Every 2000 iterations it saves the model and a grid of samples to runs/ddpm/,
always drawn from the same starting noise, so you can watch the faces form.
At the end it draws the figures in ddpm/figures/.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from ddpm import ddpm
from shared import data, plots
from shared.unet import UNet

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=80_000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--out", default="runs/ddpm")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

images = data.load(fake=args.fake)
model = UNet().to(device)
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

# The starting noise for the sample grids, made once with its own generator, so nothing
# re-seeds the global one (that used to make training repeat the same batches).
# DDPM's per-step noise still varies, so grids differ slightly between checkpoints.
grid_noise = torch.randn(8, 3, 64, 64, generator=torch.Generator().manual_seed(0))

tick, last = time.time(), start - 1
for it in range(start, args.iters + 1):
    x0 = data.get_batch(images, args.batch).to(device)
    with torch.autocast(device, dtype=torch.bfloat16):  # bf16 is ~1.4x faster on Apple GPUs
        loss = ddpm.loss(model, x0)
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
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "iter": it},
                   out / "model.pt")
        plots.save_samples(ddpm.sample(ema, 8, device, x=grid_noise), out / f"samples-{it:06d}.png")

# Done: draw the figures that explain DDPM into ddpm/figures/.
if not args.fake:
    from ddpm import figures
    figures.make_all(images)
