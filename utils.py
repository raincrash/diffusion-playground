"""Small helpers shared by the scripts."""

import torch

from unet import UNet


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(dev):
    """Wait for the GPU to finish, so timings are honest."""
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


def load_model(path, dev, use_ema=True):
    """Returns (model, checkpoint dict). Uses the EMA weights when there are any."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = new_model(**ckpt["config"])
    model.load_state_dict(ckpt["ema"] if use_ema and ckpt["ema"] is not None else ckpt["model"])
    return model.to(dev).eval(), ckpt


def new_model(**config):
    model = UNet(**config)
    model.config = config  # remembered so checkpoints can rebuild the same network
    return model
