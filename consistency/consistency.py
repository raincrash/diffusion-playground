"""Consistency models: Song, Dhariwal, Chen & Sutskever, "Consistency Models", 2023.
https://arxiv.org/abs/2303.01469

Here: consistency distillation (Algorithm 2) of the trained DDPM, and multistep
sampling (Algorithm 1). Equation and algorithm numbers refer to that paper.

The idea in three lines:
  1. With DDIM (eta = 0) every starting noise follows one fixed path down to one face.
  2. Train a network f(x_t, t) that jumps from ANY point of a path straight to its end.
  3. Generate: one network call, f(noise, 999). Or a few: jump, re-noise a bit, jump again.

The paper works with noise levels sigma (x = x0 + sigma * noise, "VE"). This file
stays on DDPM's 1000 steps and its x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) noise;
the comments say where that changes a formula.
"""

import torch

from ddim.ddim import timesteps
from ddpm.ddpm import add_noise, alpha_bars, at, predict_x0  # predict_x0: the teacher's step only

# --- The time grid (Section 4) ----------------------------------------------------
# The paper splits time into N points t_1 < ... < t_N and only ever relates neighbours.
# Here they are DDIM's evenly spaced steps: N = 20 gives 0, 52, 105, ..., 946, 999.
# Why 20: the paper used N = 18 for CIFAR-10 (40 for the larger datasets), and DDIM's
# README shows this DDPM already looks finished at 20 DDIM steps. The consistency model
# learns to land where 19 such DDIM steps would, so a finer grid would not buy much,
# while every extra point is one more link the training signal has to pass along.
N = 20
TS = torch.tensor(sorted(timesteps(N)))  # t_1 = 0, ..., t_N = 999

# The paper's c_skip and c_out (Appendix C) live on its noise level sigma. Written with
# DDPM's sigma_t = sqrt(1 - alpha_bar_t) / sqrt(alpha_bar_t) they switch over slowly: c_skip
# is still 0.89 at t = 52, so the untrained student would keep most of the noise at the low
# grid points instead of using DDPM's (good) guess of x0 there. Latent Consistency Models
# (Luo et al. 2023, arXiv 2310.04378), which distil a noise-predicting DDPM-style model like
# ours, use the same formulas on the step number t, scaled by 10, so the switch is over by t = 1.
SIGMA_DATA = 0.5  # the paper's sigma_data, roughly the spread of pixel values in [-1, 1]


# --- The consistency function (Eq. 5, Appendix C) ---------------------------------
def coefficients(t):
    """c_skip and c_out of Eq. 5, the paper's formulas in LCM's form (t_min = 0 here):

        c_skip = sigma_data^2 / ((10 t)^2 + sigma_data^2)      1 at t = 0,  1e-6 at t = 52
        c_out  = 10 t / sqrt((10 t)^2 + sigma_data^2)           0 at t = 0,  ~1 from t = 1 on
    """
    s = 10 * t.float().view(-1, 1, 1, 1)
    return SIGMA_DATA**2 / (s**2 + SIGMA_DATA**2), s / (s**2 + SIGMA_DATA**2).sqrt()


def f(model, x, t):
    """Eq. 5: f(x, t) = c_skip(t) * x + c_out(t) * F(x, t), with F = the network's output, read
    directly as the clean image, as in the paper.

    Why not reuse DDPM's guess of x0 from the predicted noise (as Latent Consistency Models do)?
    That guess, (x_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t), divides the network's
    error by sqrt(alpha_bar_t), which is 0.006 at t = 999: every error in the noise becomes
    157 times bigger in the face. One-step samples live exactly there. On the 2D toy data the
    direct output landed one-step samples about twice as close to the data (see the README).
    The price: the student starts from the DDPM weights, which output noise, not faces. So it
    does not start as "DDIM in one step"; it first has to relearn what its output means.

    Boundary condition f(x, t_1) = x: at t_1 = 0, c_skip = 1 and c_out = 0, so whatever the
    network says, a point that is already at the end of its path stays where it is."""
    c_skip, c_out = coefficients(t)
    return c_skip * x + c_out * model(x, t).float()


# --- The teacher's ODE step (Phi in Algorithm 2) ------------------------------------
def ddim_step(model, x, t, t_prev):
    """One DDIM step with eta = 0 (DDIM Eq. 12), from step t to an earlier step t_prev.
    This is a step along the probability-flow ODE of the DDPM model (DDIM Section 4.3),
    i.e. the paper's solver Phi. t and t_prev are one step number per image."""
    eps = model(x, t).float()
    ab_prev = at(alpha_bars, t_prev)
    return ab_prev.sqrt() * predict_x0(x, t, eps) + (1 - ab_prev).sqrt() * eps


# --- Training: consistency distillation (Algorithm 2) -------------------------------
def pseudo_huber(a, b):
    """d(x, y) = sqrt(||x - y||^2 + c^2) - c, one number per image.
    From Song & Dhariwal 2023, "Improved Techniques for Training Consistency Models"
    (arXiv 2310.14189, Section 3.3), with their c = 0.00054 * sqrt(dim) (0.06 for 3x64x64).
    Like L2 for tiny differences, like L1 for big ones, so a few bad pairs don't dominate.
    The original paper's best results used LPIPS (a learned perceptual distance), which
    needs an extra pretrained network; Pseudo-Huber needs none."""
    c = 0.00054 * a[0].numel() ** 0.5
    return ((a - b).pow(2).flatten(1).sum(1) + c**2).sqrt() - c


def loss(model, target, teacher, x0, bf16=False):
    """Algorithm 2, one minibatch, with lambda(t_n) = 1 as in the paper.

    model:   the student f_theta, the only one that learns
    target:  f_theta^-, a slow copy of the student (see train.py for its EMA)
    teacher: the frozen DDPM network, used only to take one ODE step
    bf16:    run all three networks in bf16 (train.py does). bf16 rounds a network's output
             by about 0.002; the student's output is the face itself, so that is a quarter of
             one grey level. (With the noise-based guess of x0 it would have been 0.36 at t = 999.)
             The teacher's DDIM step uses the noise directly, so it is fine in bf16 too.
    """
    n = torch.randint(0, N - 1, (len(x0),))  # n ~ U[1, N-1], here 0-based
    t_next, t = TS[n + 1].to(x0.device), TS[n].to(x0.device)
    x_next = add_noise(x0, t_next, torch.randn_like(x0))  # a point on the way to step t_{n+1}
    with torch.autocast(x0.device.type, dtype=torch.bfloat16, enabled=bf16):
        with torch.no_grad():
            x_hat = ddim_step(teacher, x_next, t_next, t)  # one ODE step to its neighbour on the path
            y = f(target, x_hat, t)                        # where the target says that point ends
        pred = f(model, x_next, t_next)                    # where the student says x_next ends
    return pseudo_huber(pred, y).mean()  # same end from both neighbours


# --- Sampling (Algorithm 1) ---------------------------------------------------------
def randn(shape, device, generator):
    """Fresh noise; from `generator` (a CPU torch.Generator) if given, so it can't touch global randomness."""
    if generator is None:
        return torch.randn(shape, device=device)
    return torch.randn(shape, generator=generator).to(device)


@torch.no_grad()
def sample(model, n, times=(999,), device="cpu", size=64, x=None, generator=None):
    """Algorithm 1. times = (999,) is one step: x0 = f(x_T, T).
    Longer lists, e.g. (999, 500), are the multistep sampler: after each jump, noise the
    result forward again to the next (smaller) time and jump again. Each round can fix
    some of what the last jump got wrong.
    Pass `x` to start from a given noise instead of a fresh one."""
    x = randn((n, 3, size, size), device, generator) if x is None else x.to(device)
    t = torch.full((len(x),), times[0], device=device, dtype=torch.long)
    x = f(model, x, t)
    for s in times[1:]:
        t = torch.full((len(x),), s, device=device, dtype=torch.long)
        # The paper adds noise of size sqrt(tau^2 - eps^2), because x sits at noise level eps,
        # not 0. Same here in DDPM's terms: x is at step t_1 = 0, so go from alpha_bar_0 to
        # alpha_bar_s with the forward process (DDPM Eq. 4 with the ratio alpha_bar_s / alpha_bar_0).
        ab = at(alpha_bars, t) / alpha_bars[TS[0]]
        x = ab.sqrt() * x + (1 - ab).sqrt() * randn(x.shape, device, generator)
        x = f(model, x, t)
    return x.clamp(-1, 1)
