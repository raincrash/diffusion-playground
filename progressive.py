"""Progressive distillation: Salimans & Ho 2022.

Start from a teacher that samples well with 2N DDIM steps. Train a student
(initialized as a copy of the teacher) to do in ONE step what the teacher does
in TWO. The student then samples with N steps. Make it the new teacher and
repeat: 64 -> 32 -> 16 -> 8 -> 4 -> 2 steps.

Training target, for a student step from t to s = t - 1/N:
  1. noise a real image to time t:            z_t
  2. run two teacher DDIM steps t -> mid -> s: z_s
  3. find the x0 that a single DDIM step from z_t would need to land exactly on
     z_s, and regress the student's x0 guess onto it.

The loss is weighted by max(SNR, 1) ("truncated SNR"), so very noisy times
still count. The student keeps the teacher's noise prediction; the paper finds
other parameterizations hold up better at 1-2 steps, which is worth trying.
"""

import torch

import ddim
from ddpm import alpha_sigma, predict_x0

sample = ddim.sample  # the student samples with DDIM, on its own N-step grid


def loss(student, teacher, x0, n_steps):
    """n_steps: the student's step count N (the teacher uses 2N)."""
    B, dev = len(x0), x0.device
    t = torch.randint(1, n_steps + 1, (B,), device=dev) / n_steps
    mid, s = t - 0.5 / n_steps, t - 1 / n_steps

    alpha_t, sigma_t = alpha_sigma(t)
    z_t = alpha_t * x0 + sigma_t * torch.randn_like(x0)

    with torch.no_grad():
        z_s = ddim.step(teacher, ddim.step(teacher, z_t, t, mid), mid, s)
        alpha_s, sigma_s = alpha_sigma(s)
        # Solve  z_s = alpha_s * x0 + sigma_s * (z_t - alpha_t * x0) / sigma_t  for x0.
        r = sigma_s / sigma_t
        target = (z_s - r * z_t) / (alpha_s - r * alpha_t)

    x0_student, _ = predict_x0(student, z_t, t)
    weight = (alpha_t**2 / sigma_t**2).clamp(min=1)
    return (weight * (x0_student - target) ** 2).mean()
