"""Distil the trained DDPM into a consistency model (Algorithm 2), on CelebA faces.

  uv run python -m consistency.train                  # 40k iterations, writes to runs/consistency/
  uv run python -m consistency.train --resume         # continue after stopping (also: --iters to change the length)
  uv run python -m consistency.train --fake --iters 4 # check the code runs, on random images

Needs the trained DDPM (runs/ddpm/model.pt): it is the teacher, and the student starts from it.
Every 2000 iterations it saves the model and a grid of one-step samples,
always from the same starting noise, so you can watch one step turn into a face.
At the end it draws the figures in consistency/figures/.
"""

import argparse
import copy
import time
from pathlib import Path

import torch

from consistency import consistency
from shared import data, plots
from shared.unet import UNet

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=40_000)
p.add_argument("--batch", type=int, default=64)
# Fine-tuning from DDPM's weights, so below DDPM's 2e-4 from scratch. The paper's CD runs used
# 8e-6 (ImageNet 64) and 1e-5 (LSUN) for 600k iterations at batch 2048. We get 15x fewer
# iterations, and the output layer has to relearn its meaning (noise -> clean image), so higher.
# In 100-iteration tests 1e-4 relearned faster than 2e-5; 4e-5 is a middle, cautious choice.
p.add_argument("--lr", type=float, default=4e-5)
p.add_argument("--teacher", default="runs/ddpm/model.pt")
p.add_argument("--out", default="runs/consistency")
p.add_argument("--resume", action="store_true")
p.add_argument("--fake", action="store_true")
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

images = data.load(fake=args.fake)
# Teacher: DDPM's EMA weights, frozen. dropout=0.0 here and below: the paper's CD runs use no
# dropout (its Table 3), and it keeps the target and the teacher deterministic.
teacher = UNet(dropout=0.0).to(device).eval().requires_grad_(False)
teacher.load_state_dict(torch.load(args.teacher, map_location=device)["ema"])
# The student starts from the teacher's weights. Those output the noise, while the student's output
# is read as the clean image, so it has to relearn that first; the features it has are a head start.
model = copy.deepcopy(teacher).train().requires_grad_(True)
# The target network theta^- of Algorithm 2, an EMA of the student with decay mu = 0.95 (the
# paper's CD setting for ImageNet 64 and LSUN). It changes a little slower than the student,
# so the student is not chasing a target that moves with every step it takes.
# (Song & Dhariwal 2023 show mu must be 0 for consistency *training*, but say it can be nonzero for distillation.)
target = copy.deepcopy(teacher)
ema = copy.deepcopy(teacher)  # a separate, slow average of the student (0.9995), for sampling, like DDPM
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
start = 1
if args.resume:
    ckpt = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    target.load_state_dict(ckpt["target"])
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    start = ckpt["iter"] + 1
else:
    (out / "log.csv").write_text("iter,loss\n")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, distilling on {device}")

# The starting noise for the sample grids, made once with its own generator,
# so drawing the grids never touches the randomness training uses.
grid_noise = torch.randn(8, 3, 64, 64, generator=torch.Generator().manual_seed(0))

tick, last = time.time(), start - 1
for it in range(start, args.iters + 1):
    x0 = data.get_batch(images, args.batch).to(device)
    loss = consistency.loss(model, target, teacher, x0, bf16=True)  # bf16 is ~1.4x faster on Apple GPUs
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for tg, e, m in zip(target.parameters(), ema.parameters(), model.parameters()):
            tg.lerp_(m, 0.05)   # theta^- = 0.95 * theta^- + 0.05 * theta   (Algorithm 2, mu = 0.95)
            e.lerp_(m, 0.0005)  # ema = 0.9995 * ema + 0.0005 * model       (for sampling only)

    if it % 100 == 0 or args.fake:
        print(f"iter {it}  loss {loss.item():.4f}  {(it - last) / (time.time() - tick):.2f} it/s", flush=True)
        tick, last = time.time(), it
        with open(out / "log.csv", "a") as f:
            f.write(f"{it},{loss.item():.5f}\n")

    if it % 2000 == 0 or it == args.iters:
        torch.save({"model": model.state_dict(), "target": target.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "iter": it}, out / "model.pt")
        plots.save_samples(consistency.sample(ema, 8, (999,), device, x=grid_noise), out / f"samples-{it:06d}.png")

# Done: draw the figures that explain consistency models into consistency/figures/.
if not args.fake:
    from consistency import figures
    figures.make_all()
