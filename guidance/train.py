"""Train a DDPM that also takes CelebA attribute labels, from scratch, with the same budget as DDPM.

  uv run python -m guidance.data                  # once: faces with their labels -> data/
  uv run python -m guidance.train                 # 80k iterations, ~12 hours on an M5 Pro, writes to runs/guidance/
  uv run python -m guidance.train --resume        # continue after stopping (also: --iters to change the length)
  uv run python -m guidance.train --fake --iters 4  # check the code runs, on random images and random labels

Every 2000 iterations it saves the model and a grid of samples (DDIM, 50 steps, w = 3),
always from the same starting noise and the same 8 labels, so you can watch the faces
form and the attributes appear. At the end it draws the figures in guidance/figures/.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from guidance import data, guidance
from guidance.guidance import label
from shared import plots

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=80_000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--out", default="runs/guidance")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

images, labels = data.load(guidance.ATTRS, fake=args.fake)  # labels: only the attributes we condition on
model = guidance.GuidedUNet().to(device)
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
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, training on {device}, "
      f"conditioned on {', '.join(guidance.ATTRS)}")

# The sample grids: fixed starting noise (made once with its own generator, so drawing the
# grids never touches the randomness training uses) and fixed labels, one per column.
grid_noise = torch.randn(8, 3, 64, 64, generator=torch.Generator().manual_seed(0))
grid_labels = torch.stack([label(), label("Male"), label("Smiling"), label("Eyeglasses"), label("Blond_Hair"),
                           label("Black_Hair"), label("Wearing_Hat"), label("Male", "Smiling", "Eyeglasses")])

tick, last = time.time(), start - 1
for it in range(start, args.iters + 1):
    x0, c = data.get_batch(images, labels, args.batch)
    with torch.autocast(device, dtype=torch.bfloat16):  # bf16 is ~1.4x faster on Apple GPUs
        loss = guidance.loss(model, x0.to(device), c.to(device))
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
        plots.save_samples(guidance.sample(ema, grid_labels, 3.0, 50, device, x=grid_noise),
                           out / f"samples-{it:06d}.png")

# Done: draw the figures that explain guidance into guidance/figures/.
if not args.fake:
    from guidance import figures
    figures.make_all(out)
