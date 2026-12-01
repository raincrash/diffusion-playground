"""DiT: Peebles & Xie, "Scalable Diffusion Models with Transformers", 2022.
https://arxiv.org/abs/2212.09748

The idea in three lines:
  1. Cut the latent into small patches and treat each patch as a token, like a ViT.
  2. Run a plain transformer over the tokens; the step t enters every block through adaLN-Zero.
  3. Turn each token back into its patch: that is the predicted noise.

Everything else is latent diffusion as in latent_diffusion/: the same autoencoder, the same
latents, the same DDPM loss and DDIM sampler. Only the network that predicts the noise changes.
Section numbers refer to the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared.unet import timestep_embedding

# 7.4M parameters (2.5M of them in adaLN), close to the latent UNet's 6.6M, so the two can be compared.
# The paper's smallest model, DiT-S, has dim 384, depth 12, heads 6 (33M).
CONFIG = dict(size=16, patch=2, dim=256, depth=6, heads=4)


def modulate(x, shift, scale):
    """adaLN: shift and scale every token by amounts computed from t (one per channel)."""
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    """A transformer block with adaLN-Zero conditioning (Section 3.2, Figure 3).

    A normal pre-norm block is   x + attn(norm(x)),  then  x + mlp(norm(x)).
    adaLN-Zero computes six vectors from the time embedding c: a shift and scale for each of
    the two norms, and a gate for each of the two branches. The layer that makes them starts
    at zero, so every gate starts at 0 and every block starts as the identity."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)  # adaLN gives the scale and shift
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)  # the "Zero" in adaLN-Zero
        nn.init.zeros_(self.ada[1].bias)

    def attn(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=1)
        x = x + gate1[:, None] * self.attn(modulate(self.norm1(x), shift1, scale1))
        x = x + gate2[:, None] * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class DiT(nn.Module):
    """Latent (3, size, size) and step t -> predicted noise (3, size, size). Same interface as the UNet."""

    def __init__(self, size=16, patch=2, dim=256, depth=6, heads=4, channels=3):
        super().__init__()
        self.patch = patch
        n = (size // patch) ** 2  # number of tokens: 64 for a 16x16 latent with 2x2 patches
        # Patchify (Section 3.2, Figure 4): each p x p patch becomes one token of size dim. A conv with
        # stride p is exactly "flatten every patch and apply the same linear layer".
        self.patchify = nn.Conv2d(channels, dim, patch, stride=patch)
        # Where each token sits. The paper uses fixed sine-cosine position embeddings; learned ones are simpler.
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.time = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        # Final layer: adaLN (shift, scale only), then a linear layer back to p * p * channels per token.
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, patch * patch * channels)
        for layer in (self.ada[1], self.out):  # zero: the untrained model predicts 0 noise
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        B, C, H, W = x.shape
        p = self.patch
        x = self.patchify(x).flatten(2).transpose(1, 2) + self.pos  # (B, tokens, dim), row by row
        c = self.time(timestep_embedding(t, 256))
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.ada(c).chunk(2, dim=1)
        x = self.out(modulate(self.norm(x), shift, scale))  # (B, tokens, p * p * C)
        # Unpatchify: every token back into its p x p patch, the patches back into a grid.
        x = x.view(B, H // p, W // p, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, C, H, W)
