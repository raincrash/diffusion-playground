"""Train one method.

  uv run train.py --method ddpm                                       # -> runs/ddpm/
  uv run train.py --method flow                                       # -> runs/flow/
  uv run train.py --method progressive --teacher runs/ddpm/model.pt   # -> runs/progressive/steps{32..2}.pt
  uv run train.py --method consistency --teacher runs/ddpm/model.pt   # -> runs/consistency/

Every run folder gets: the checkpoint(s), <name>-log.csv (loss over time),
<name>-loss.png, and a sample grid every --save-every iterations (always from
the same starting noise, also kept in <name>-previews.pt for visualize.py).

Stopped halfway? Run the same command again: it resumes from the last save.
--fresh starts over. --fake trains on random images (checks the code, learns nothing).
"""

import argparse
import copy
import time
from pathlib import Path

import torch

import consistency
import data
import ddim
import ddpm
import flow_matching
import plots
import progressive
from utils import device, ema_update, load_model, new_model, sync

WARMUP = 1000  # iterations of linear learning-rate warmup


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["ddpm", "flow", "progressive", "consistency"])
    p.add_argument("--iters", type=int, default=None, help="training steps (per round for progressive)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--ema", type=float, default=0.9995, help="EMA decay of the weights we sample from")
    p.add_argument("--teacher", help="checkpoint of the DDPM teacher (distillation only)")
    p.add_argument("--start-steps", type=int, default=64, help="progressive: teacher's DDIM steps in round 1")
    p.add_argument("--min-steps", type=int, default=2, help="progressive: stop at this many student steps")
    p.add_argument("--grid-steps", type=int, default=64, help="consistency: N, the time grid it is trained on")
    p.add_argument("--target-ema", type=float, default=0.95, help="consistency: EMA decay of the target network")
    p.add_argument("--out", help="output folder (default runs/<method>)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--fresh", action="store_true", help="ignore existing checkpoints and start over")
    p.add_argument("--fp32", action="store_true", help="train in full fp32 (default: bf16 autocast, ~1.4x faster on mps)")
    p.add_argument("--fake", action="store_true", help="random data, for a quick code check")
    a = p.parse_args()
    a.out = Path(a.out or f"runs/{a.method}")
    # Sized for ~2 it/s on an M5 Pro (bf16, batch 64): about 5-6 hours per method.
    defaults = {"ddpm": (40_000, 2e-4), "flow": (40_000, 2e-4),
                "progressive": (4_000, 5e-5), "consistency": (20_000, 2e-5)}[a.method]
    a.iters = a.iters or defaults[0]
    a.lr = a.lr or defaults[1]
    return a


def fit(name, model, loss_fn, args, dev, batches, preview, ema=None, extra_nets=None, after_step=None, **info):
    """The training loop every method shares.

    Adam with warmup, gradient clipping, an optional EMA copy, a CSV loss log,
    and a checkpoint + sample grid every --save-every iterations.
    extra_nets: other networks to save and restore with the model (e.g. consistency's target).
    """
    extra_nets = extra_nets or {}
    nets = {"model": model, "ema": ema, **extra_nets}
    ckpt_path, log_path = args.out / f"{name}.pt", args.out / f"{name}-log.csv"
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_it = 0
    if ckpt_path.exists() and not args.fresh:
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        for key, net in nets.items():
            if net is not None:
                net.load_state_dict(ckpt[key])
        opt.load_state_dict(ckpt["opt"])
        start_it = ckpt["iters"]
        print(f"[{name}] resuming at iteration {start_it}")
    if start_it >= args.iters:
        return
    if start_it == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        log_path.write_text("iter,loss,it_per_s\n")

    model.train()
    losses, tick = [], time.time()
    for it in range(start_it + 1, args.iters + 1):
        for group in opt.param_groups:
            group["lr"] = args.lr * min(1.0, it / WARMUP)
        # bf16 autocast: the network runs in bfloat16, weights and optimizer stay fp32.
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=not args.fp32 and dev.type != "cpu"):
            loss = loss_fn(next(batches).to(dev)).float()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            ema_update(ema, model, args.ema)
        if after_step:
            after_step()
        losses.append(loss.item())

        if it % args.log_every == 0 or it == args.iters:
            sync(dev)
            speed = len(losses) / (time.time() - tick)
            mean = sum(losses) / len(losses)
            print(f"[{name}] {it}/{args.iters}  loss {mean:.4f}  {speed:.2f} it/s", flush=True)
            with open(log_path, "a") as f:
                f.write(f"{it},{mean:.6f},{speed:.3f}\n")
            losses, tick = [], time.time()

        if it % args.save_every == 0 or it == args.iters:
            state = {k: net.state_dict() for k, net in nets.items() if net is not None}
            torch.save({"method": args.method, "config": model.config, "iters": it,
                        "opt": opt.state_dict(), "ema": None, **state, **info}, ckpt_path)
            net = (ema if ema is not None else model).eval()
            torch.manual_seed(0)  # same noise every time, so grids are comparable across iterations
            samples = preview(net)
            plots.save_samples(samples, args.out / f"{name}-{it:06d}.png", f"{name}, iteration {it}")
            # Keep every preview, for visualize.py's "faces appearing during training" figure.
            previews_path = args.out / f"{name}-previews.pt"
            previews = torch.load(previews_path) if previews_path.exists() else {}
            previews[it] = samples.half().cpu()
            torch.save(previews, previews_path)
            plots.plot_losses({name: log_path}, args.out / f"{name}-loss.png", f"{args.method}: {name}")
            model.train()


def main():
    args = parse_args()
    dev = device()
    batches = data.batches(args.batch, fake=args.fake)
    print(f"{args.method} on {dev}, {args.iters} iters, batch {args.batch}, lr {args.lr}")

    if args.method in ("ddpm", "flow"):
        model = new_model().to(dev)
        ema = copy.deepcopy(model).requires_grad_(False)
        print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
        method = ddpm if args.method == "ddpm" else flow_matching
        # DDPM previews use 50 DDIM steps: 1000 DDPM steps would make every save slow.
        sampler = ddim.sample if args.method == "ddpm" else flow_matching.sample
        fit("model", model, lambda x: method.loss(model, x), args, dev, batches,
            preview=lambda net: sampler(net, 16, 50, dev), ema=ema)

    elif args.method == "progressive":
        teacher, _ = load_model(args.teacher, dev)
        teacher.requires_grad_(False)
        n = args.start_steps // 2
        while n >= args.min_steps:
            student = copy.deepcopy(teacher).requires_grad_(True)
            fit(f"steps{n}", student, lambda x: progressive.loss(student, teacher, x, n), args, dev, batches,
                preview=lambda net: progressive.sample(net, 16, n, dev), steps=n)
            teacher = student.eval().requires_grad_(False)
            n //= 2

    elif args.method == "consistency":
        teacher, _ = load_model(args.teacher, dev)
        teacher.requires_grad_(False)
        student = copy.deepcopy(teacher).requires_grad_(True)
        target = copy.deepcopy(teacher)  # EMA of the student, used for the training targets
        ema = copy.deepcopy(teacher)     # slower EMA, used for sampling
        fit("model", student, lambda x: consistency.loss(student, target, teacher, x, args.grid_steps),
            args, dev, batches, preview=lambda net: consistency.sample(net, 16, 1, dev), ema=ema,
            extra_nets={"target": target}, after_step=lambda: ema_update(target, student, args.target_ema),
            steps=1)


if __name__ == "__main__":
    main()
