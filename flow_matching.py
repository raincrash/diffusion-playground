"""Flow matching / rectified flow: Lipman et al. 2022, Liu et al. 2022.

A different way to train, with the same UNet. Connect each image x0 to a noise
sample eps with a straight line,
    x_t = (1 - t) * x0 + t * eps,
and train the network to predict the velocity along that line, v = eps - x0.

Sampling integrates that velocity backwards from noise (t = 1) to an image
(t = 0) with plain Euler steps. Because the training paths are straight, the
learned paths are fairly straight too, which is why few steps already work.
(DDPM's paths, viewed as an ODE, curve much more.)
"""

import torch
import torch.nn.functional as F


def loss(model, x0):
    t = torch.rand(len(x0), device=x0.device)
    eps = torch.randn_like(x0)
    tt = t.view(-1, 1, 1, 1)
    x_t = (1 - tt) * x0 + tt * eps
    return F.mse_loss(model(x_t, t), eps - x0)


@torch.no_grad()
def sample(model, n, steps=50, device="cpu", size=64, trace=None):
    """Euler integration of the learned velocity from t = 1 to t = 0.
    trace: pass a list to record (t, x_t, predicted x0) at every step, for visualize.py."""
    x = torch.randn(n, 3, size, size, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    for t, s in zip(times[:-1], times[1:]):
        v = model(x, t.expand(n))
        if trace is not None:  # following v all the way to t = 0 gives the current guess of x0
            trace.append((t.item(), x.cpu(), (x - t * v).clamp(-1, 1).cpu()))
        x = x + (s - t) * v  # Euler step; s - t < 0
    return x.clamp(-1, 1)
