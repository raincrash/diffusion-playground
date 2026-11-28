"""CelebA faces at 64x64.

`uv run python -m shared.data` prepares the data once: downloads the 202,599
aligned celebrity faces (1.4 GB, from the nielsr/CelebA-faces mirror on Hugging
Face), crops each to the central 140x140 pixels, shrinks it to 64x64, and saves
them all as one array: data/celeba64.npy (2.5 GB).
"""

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ARRAY = Path(__file__).parent.parent / "data" / "celeba64.npy"


def load(fake=False):
    """All faces as one uint8 tensor (N, 64, 64, 3), kept in memory.
    fake=True gives 256 random images instead, for checking that code runs."""
    if fake:
        return torch.randint(0, 256, (256, 64, 64, 3), dtype=torch.uint8)
    if not ARRAY.exists():
        raise SystemExit("data/celeba64.npy not found: run `uv run python -m shared.data` first")
    return torch.from_numpy(np.load(ARRAY))


def get_batch(images, n):
    """n random faces as floats in [-1, 1], shape (n, 3, 64, 64), half of them mirrored."""
    x = images[torch.randint(len(images), (n,))]
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
    flip = torch.rand(n) < 0.5
    x[flip] = x[flip].flip(-1)
    return x


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = snapshot_download("nielsr/CelebA-faces", repo_type="dataset", allow_patterns="data/*.parquet")
    faces = []
    for file in sorted(Path(folder).glob("data/*.parquet")):
        for item in pq.read_table(file, columns=["image"]).column("image").to_pylist():
            img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")  # 178 x 218
            left, top = (img.width - 140) // 2, (img.height - 140) // 2
            img = img.crop((left, top, left + 140, top + 140)).resize((64, 64), Image.BICUBIC)
            faces.append(np.asarray(img))
        print(f"{len(faces)} faces")
    ARRAY.parent.mkdir(exist_ok=True)
    np.save(ARRAY, np.stack(faces))


if __name__ == "__main__":
    prepare()
