"""The network every method shares: a small version of the DDPM UNet.

Input: a noisy image x (B x 3 x 64 x 64) and its timestep t (B,), a number
between 0 and 1000 (DDPM uses the integers 0..999).
Output: a tensor with the same shape as x. What that output *means* depends on
the method: in DDPM it is the noise that was added to the image.

Layout at 64x64 with ch=64, mults=(1, 2, 2, 2):
  64x64 (64 ch) -> 32x32 (128) -> 16x16 (128, + attention) -> 8x8 (128)
  then back up, with skip connections from the matching resolution.
About 9M parameters (the CIFAR-10 model in the DDPM paper is 36M).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal features of t, like positional encodings in transformers:
    tells the network how noisy its input is."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    """Two 3x3 convs with a residual connection; the time embedding is added in between."""

    def __init__(self, c_in, c_out, t_dim, dropout):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.time = nn.Linear(t_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(32, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(t)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    """Single-head self-attention over all pixels (only used at 16x16 and below)."""

    def __init__(self, c):
        super().__init__()
        self.norm, self.qkv, self.proj = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q, k, v)  # (B, HW, C)
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class Block(nn.Module):
    def __init__(self, c_in, c_out, t_dim, dropout, attention):
        super().__init__()
        self.res = ResBlock(c_in, c_out, t_dim, dropout)
        self.attn = Attention(c_out) if attention else nn.Identity()

    def forward(self, x, t):
        return self.attn(self.res(x, t))


class UNet(nn.Module):
    def __init__(self, ch=64, mults=(1, 2, 2, 2), blocks=2, attn_res=(16,), dropout=0.1, size=64):
        super().__init__()
        self.ch = ch
        t_dim = 4 * ch
        self.time = nn.Sequential(nn.Linear(ch, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)

        # Down path: remember every output's channel count for the skip connections.
        self.down, skips, c, res = nn.ModuleList(), [ch], ch, size
        for i, m in enumerate(mults):
            for _ in range(blocks):
                self.down.append(Block(c, ch * m, t_dim, dropout, res in attn_res))
                c = ch * m
                skips.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))  # downsample
                skips.append(c)
                res //= 2

        self.mid = nn.ModuleList([Block(c, c, t_dim, dropout, True), Block(c, c, t_dim, dropout, False)])

        # Up path: each block takes the previous output concatenated with one skip.
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(Block(c + skips.pop(), ch * m, t_dim, dropout, res in attn_res))
                c = ch * m
            if i > 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, c, 3, padding=1)))
                res *= 2

        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t):
        t = self.time(timestep_embedding(t, self.ch))
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            h = layer(h, t) if isinstance(layer, Block) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, t)
        for layer in self.up:
            h = layer(torch.cat([h, hs.pop()], dim=1), t) if isinstance(layer, Block) else layer(h)
        return self.out(h)
