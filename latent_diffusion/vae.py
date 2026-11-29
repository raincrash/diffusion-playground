"""The autoencoder of latent diffusion (Rombach et al. 2021, Section 3.1, "Perceptual Image Compression").

A face x (3 x 64 x 64, 12,288 numbers) is squeezed into a latent z (3 x 16 x 16, 768 numbers,
16x fewer) and back. Diffusion then runs on z instead of x.

It is a VAE with a KL penalty, like Stable Diffusion's autoencoder ("KL-reg." in the paper):
the encoder outputs a mean and a log-variance per latent number, z is drawn from that Gaussian,
and a small KL term pulls the Gaussians towards N(0, 1). The paper also trains it with a
perceptual (LPIPS) loss and a GAN discriminator, for sharp reconstructions; we leave both out
(see the README), so our reconstructions are softer.

The paper calls the downsampling factor f: f = 64 / 16 = 4 here, with c = 3 latent channels,
exactly its "LDM-4" / "KL-f4" setting (Stable Diffusion uses f = 8, c = 4).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BETA = 1e-6  # KL weight, the value in the paper's KL-f4 config (see loss() for why it is so small)


class Res(nn.Module):
    """Two 3x3 convs with a residual connection (the UNet's ResBlock, without the time input)."""

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
                                  nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class VAE(nn.Module):
    def __init__(self, ch=64, z_ch=3):
        super().__init__()
        c2 = 2 * ch
        self.encoder = nn.Sequential(                                  # 3 x 64 x 64
            nn.Conv2d(3, ch, 3, padding=1), Res(ch),                   # 64 x 64 x 64
            nn.Conv2d(ch, c2, 4, stride=2, padding=1), Res(c2),        # 128 x 32 x 32
            nn.Conv2d(c2, c2, 4, stride=2, padding=1), Res(c2), Res(c2),  # 128 x 16 x 16
            nn.GroupNorm(32, c2), nn.SiLU(), nn.Conv2d(c2, 2 * z_ch, 3, padding=1))  # mean and log-variance
        self.decoder = nn.Sequential(                                  # 3 x 16 x 16
            nn.Conv2d(z_ch, c2, 3, padding=1), Res(c2), Res(c2),       # 128 x 16 x 16
            nn.Upsample(scale_factor=2), nn.Conv2d(c2, c2, 3, padding=1), Res(c2),  # 128 x 32 x 32
            nn.Upsample(scale_factor=2), nn.Conv2d(c2, ch, 3, padding=1), Res(ch),  # 64 x 64 x 64
            nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))        # 3 x 64 x 64

    def encode(self, x):
        """x -> (mean, logvar) of the Gaussian q(z | x), each 3 x 16 x 16."""
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        return mean, logvar.clamp(-30, 20)  # as in the paper's code: keeps exp(logvar) finite

    def decode(self, z):
        return self.decoder(z)


def sample_z(mean, logvar):
    """The reparameterisation trick: z = mean + std * eps, so gradients flow through mean and std."""
    return mean + (0.5 * logvar).exp() * torch.randn_like(mean)


def kl(mean, logvar):
    """KL( N(mean, exp(logvar)) || N(0, 1) ), summed over the 768 latent numbers of each image.
    Per number it is 0.5 * (mean^2 + var - 1 - log var): zero only when mean = 0 and var = 1."""
    return 0.5 * (mean**2 + logvar.exp() - 1 - logvar).sum((1, 2, 3))


def loss(vae, x):
    """Reconstruction + BETA * KL, both summed per image and averaged over the batch (like the paper's code).

    L1, not L2: squared error forgives many small errors, so it settles for a blurry average;
    L1 punishes them more and gives sharper reconstructions (the paper also uses L1, plus LPIPS).
    BETA is tiny: summed per image both terms are in the hundreds to thousands, so BETA * KL is
    about a millionth of the loss. The paper wants an autoencoder that keeps detail ("mild
    compression"), and leaves the modelling of the latents to the diffusion model. So the KL only
    nudges: it keeps a little noise in z (the decoder must cope with nearby latents, so the
    latent space is smooth) and stops the values drifting off to huge sizes. A large BETA would
    squeeze every face towards the same Gaussian and blur the reconstructions. Because the
    latents are not forced to N(0, 1), latent diffusion rescales them (the "scale factor", ldm.py).
    Returns the total loss and the two parts (per pixel / per latent number, for logging)."""
    mean, logvar = vae.encode(x)
    x_rec = vae.decode(sample_z(mean, logvar))
    rec, k = (x - x_rec).abs().sum((1, 2, 3)).mean(), kl(mean, logvar).mean()
    return rec + BETA * k, rec / x[0].numel(), k / mean[0].numel()
