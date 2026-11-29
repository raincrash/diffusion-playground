"""Editing with a trained diffusion model, without training anything new.

Three tricks, all run on the DDPM network from ddpm/ as it is:

  1. DDIM inversion (Song, Meng & Ermon 2020, "Denoising Diffusion Implicit Models",
     Section 4.3 / 5.4): run the deterministic DDIM step backwards, face -> noise.
     The noise is a code for that face: DDIM turns it back into (almost) the same face.
     https://arxiv.org/abs/2010.02502
  2. SDEdit (Meng et al. 2021, "SDEdit: Guided Image Synthesis and Editing with
     Stochastic Differential Equations"): noise a rough picture part of the way,
     then denoise it. The model keeps the layout and makes it look real.
     https://arxiv.org/abs/2108.01073
  3. RePaint (Lugmayr et al. 2022, "RePaint: Inpainting using Denoising Diffusion
     Probabilistic Models"): fill in a hole. At every step, keep the known pixels
     (noised to that step) and let the model generate the rest; go back and forth
     a few times so both parts agree.
     https://arxiv.org/abs/2201.09865

All randomness comes from an explicit torch.Generator (on the CPU, so the same seed
gives the same noise on any device). Nothing here touches the global random state.
"""

import math

import torch

from ddim.ddim import timesteps
from ddpm.ddpm import add_noise, alpha_bars, predict_x0


def randn(shape, gen, device):
    """Gaussian noise from `gen`, drawn on the CPU and moved to `device`."""
    return torch.randn(shape, generator=gen).to(device)


def ab(s):
    """alpha_bar at step s, with s = -1 meaning the clean image (alpha_bar = 1)."""
    return alpha_bars[s].item() if s >= 0 else 1.0


@torch.no_grad()
def denoise_step(model, x, s, s_prev, gen):
    """One random denoising step from step s down to step s_prev < s.

    This is DDIM's Eq. 12 with eta = 1: guess x0, then rebuild x at s_prev from the
    guess, part of the predicted noise and some fresh noise. For s_prev = s - 1 it is
    DDPM's Algorithm 2 (same mean; the variance is the posterior's beta_tilde instead
    of beta, the other choice the DDPM paper allows). It also works for bigger jumps,
    which RePaint needs, and gives a DDPM-like sampler that visits fewer steps."""
    t = torch.full((len(x),), s, device=x.device, dtype=torch.long)
    eps = model(x, t)
    x0 = predict_x0(x, t, eps)
    a, a_prev = ab(s), ab(s_prev)
    sigma = math.sqrt((1 - a_prev) / (1 - a) * (1 - a / a_prev))  # DDIM Eq. 16, eta = 1
    noise = randn(x.shape, gen, x.device) if s_prev >= 0 else 0  # the last step adds no noise
    return math.sqrt(a_prev) * x0 + math.sqrt(1 - a_prev - sigma**2) * eps + sigma * noise


# --- 1. DDIM inversion --------------------------------------------------------------
@torch.no_grad()
def invert(model, x0, steps=50):
    """Clean images -> the starting noise x_999 that DDIM (eta = 0) turns back into them.

    DDIM sampling with eta = 0 is a deterministic map noise -> face, one small step at
    a time (it is a discretised ODE, Section 4.3). Run each step the other way and you
    walk from the face up to the noise. ddim.sample goes from step s down to s_prev:

        x_prev = sqrt(ab_prev) * guess_of_x0 + sqrt(1 - ab_prev) * eps(x_s, s)

    Inversion swaps the roles: from the less noisy x_prev up to x_s,

        x_s    = sqrt(ab_s)    * guess_of_x0 + sqrt(1 - ab_s)    * eps(x_prev, s_prev)

    APPROXIMATION: the exact step would need the noise predicted at the step we are
    going to, eps(x_s, s), but x_s is what we are computing. So we use the prediction
    at the step we are at, eps(x_prev, s_prev). Neighbouring steps predict nearly the
    same noise, so with many small steps the error is small; with few big steps it
    grows, and the reconstruction drifts from the original."""
    # The same levels ddim.sample visits, in reverse: clean (-1), then 0, ..., 999.
    levels = [-1] + timesteps(steps)[::-1]
    x = x0
    for s_prev, s in zip(levels[:-1], levels[1:]):
        # At the clean level there is no timestep; t = 0 (alpha_bar = 0.9999) is the closest.
        t = torch.full((len(x),), max(s_prev, 0), device=x.device, dtype=torch.long)
        eps = model(x, t)
        a_prev, a = ab(s_prev), ab(s)
        guess = (x - math.sqrt(1 - a_prev) * eps) / math.sqrt(a_prev)  # predict_x0, also for the clean level
        x = math.sqrt(a) * guess + math.sqrt(1 - a) * eps
    return x


# --- 2. SDEdit -------------------------------------------------------------------------
@torch.no_grad()
def sdedit(model, x, t0, gen):
    """A rough picture x (e.g. a few blobs of colour) -> a realistic face with the same layout.

    1. Noise it to an intermediate step t0 with the forward process (DDPM Eq. 4):
           x_t0 = sqrt(alpha_bar_t0) * x + sqrt(1 - alpha_bar_t0) * noise
       Enough noise hides the difference between "a crude painting" and "a real face",
       but the coarse colours and layout survive.
    2. Denoise from t0 to 0 with the random DDPM sampler, one step at a time.

    SDEdit uses the stochastic sampler (the reverse SDE), not the deterministic ODE,
    so that is what we do here: every step from t0 down to the clean image, as in DDPM.
    t0 is the knob: small t0 stays close to the input, large t0 forgets it."""
    t = torch.full((len(x),), t0, device=x.device, dtype=torch.long)
    x = add_noise(x, t, randn(x.shape, gen, x.device))
    for s in range(t0, -1, -1):
        x = denoise_step(model, x, s, s - 1, gen)
    return x.clamp(-1, 1)


# --- 3. RePaint inpainting -------------------------------------------------------------
@torch.no_grad()
def inpaint(model, x0, mask, steps=250, jump=10, resample=10, gen=None):
    """Fill in the pixels where mask = 0, keep the ones where mask = 1 (RePaint, Algorithm 1).

    At each step from s to s_prev, two versions of x_prev are made and glued together:
        known   = x0 noised to s_prev (Eq. 4), exact, since we have those pixels
        unknown = one denoising step of the model from x_s
        x_prev  = mask * known + (1 - mask) * unknown            (RePaint Eq. 8)

    The model only ever sees the known pixels through x_s, after they were mixed in.
    On its own that gives fills that don't match the rest of the face: the model
    adapted to the known region one step late. So RePaint resamples: after going
    down `jump` steps, it adds noise back to go up those `jump` steps again (Eq. 9,
    the forward process from s_low to s_high) and redoes them. This is done
    `resample` times per stretch, giving the generated region more chances to fit.
    resample = 1 turns resampling off.

    Paper settings: 250 steps (a respaced DDPM schedule), jump = 10, resample = 10,
    which are the defaults here."""
    gen = gen if gen is not None else torch.Generator().manual_seed(0)
    ts = timesteps(steps) + [-1]  # 999 ... 0, then the clean image
    x = randn(x0.shape, gen, x0.device)
    for a in range(0, len(ts) - 1, jump):
        block = ts[a:a + jump + 1]  # e.g. [999, 995, ..., 959]: go down this stretch
        for r in range(resample):
            for s, s_prev in zip(block[:-1], block[1:]):
                if s_prev >= 0:
                    t_prev = torch.full((len(x0),), s_prev, device=x0.device, dtype=torch.long)
                    known = add_noise(x0, t_prev, randn(x0.shape, gen, x0.device))
                else:
                    known = x0
                unknown = denoise_step(model, x, s, s_prev, gen)
                x = mask * known + (1 - mask) * unknown
            if r < resample - 1:
                # Go back up from the bottom to the top of the stretch with the forward
                # process: x_high = sqrt(ab_high / ab_low) * x_low + sqrt(1 - ab_high / ab_low) * noise.
                # (The paper adds noise one step at a time; one jump has the same distribution.)
                ratio = ab(block[0]) / ab(block[-1])
                x = math.sqrt(ratio) * x + math.sqrt(1 - ratio) * randn(x.shape, gen, x.device)
    return x.clamp(-1, 1)
