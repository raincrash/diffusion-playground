"""Sample from a checkpoint, time it, and score it with FID.

  uv run evaluate.py --ckpt runs/ddpm/model.pt --sampler ddim --steps 50

Writes n samples as PNGs to results/samples/<sampler>-<steps>/ and appends a row
to results/results.json. FID compares them with 10k real CelebA faces.

FID: run both image sets through an Inception network (clean-fid's version,
downloaded the first time) and compare the two clouds of 2048-d features as
Gaussians: distance between the means plus a term for the covariances.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import consistency
import data
import ddim
import ddpm
import flow_matching
import progressive
from utils import device, load_model, sync

SAMPLERS = {"ddpm": ddpm.sample, "ddim": ddim.sample, "flow": flow_matching.sample,
            "progressive": progressive.sample, "consistency": consistency.sample}
RESULTS = Path("results")
REAL = data.ROOT / "fid_real_10k"
REAL_FEATURES = data.ROOT / "fid_real_10k.npy"


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def write_real_reference(n=10_000, seed=0):
    """Save n random real faces as PNGs once; FID compares against this folder."""
    if REAL.exists() and len(list(REAL.glob("*.png"))) >= n:
        return
    REAL.mkdir(parents=True, exist_ok=True)
    faces = np.load(data.ARRAY, mmap_mode="r")
    for i, j in enumerate(np.random.default_rng(seed).choice(len(faces), n, replace=False)):
        Image.fromarray(np.array(faces[j])).save(REAL / f"{i:05d}.png")


def inception_features(folder, dev):
    from cleanfid.fid import build_feature_extractor, get_folder_features
    model = build_feature_extractor("clean", dev)
    return get_folder_features(str(folder), model, num_workers=0, device=dev, mode="clean", verbose=False)


def frechet_distance(a, b):
    """FID = |mu_a - mu_b|^2 + trace(C_a + C_b - 2 sqrt(C_a C_b))."""
    from scipy import linalg
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(cov_a @ cov_b).real  # tiny imaginary parts are numerical noise
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean))


def fid(folder, dev):
    if not REAL_FEATURES.exists():
        write_real_reference()
        np.save(REAL_FEATURES, inception_features(REAL, dev))
    return frechet_distance(inception_features(folder, dev), np.load(REAL_FEATURES))


def run(ckpt, sampler, steps, n=10_000, batch=250, with_fid=True, seed=0):
    """Returns a results row: {label, sampler, steps, fid, sec_per_image}."""
    dev = device()
    model, _ = load_model(ckpt, dev)
    label = f"{sampler}-{steps}"
    out = RESULTS / "samples" / label
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    seconds, done = 0.0, 0
    while done < n:
        b = min(batch, n - done)
        sync(dev)
        start = time.time()
        x = SAMPLERS[sampler](model, b, steps, dev)
        sync(dev)
        seconds += time.time() - start
        for i, img in enumerate(to_uint8(x)):
            Image.fromarray(img).save(out / f"{done + i:05d}.png")
        done += b

    row = {"label": label, "ckpt": str(ckpt), "sampler": sampler, "steps": steps, "n": n,
           "sec_per_image": seconds / n, "fid": None}
    if with_fid:
        row["fid"] = fid(out, dev)
    print(json.dumps(row))
    return row


def save_row(row):
    path = RESULTS / "results.json"
    rows = [r for r in (json.loads(path.read_text()) if path.exists() else []) if r["label"] != row["label"]]
    path.write_text(json.dumps(rows + [row], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--sampler", required=True, choices=SAMPLERS)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--no-fid", action="store_true")
    a = p.parse_args()
    save_row(run(a.ckpt, a.sampler, a.steps, a.n, a.batch, with_fid=not a.no_fid))
