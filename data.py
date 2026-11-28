"""CelebA faces at 64x64.

`uv run data.py` prepares the data once:
  1. downloads the 202,599 aligned faces (178x218 JPEGs, 1.4 GB of parquet)
     from the nielsr/CelebA-faces mirror on Hugging Face,
  2. center-crops each face to 140x140 and resizes it to 64x64,
  3. stores them all in one uint8 array, data/celeba64.npy (2.5 GB).

Training then reads that array straight from disk (memory-mapped), so no JPEG
decoding happens in the training loop.
"""

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).parent / "data"
ARRAY = ROOT / "celeba64.npy"
MIRROR = "nielsr/CelebA-faces"
SIZE, CROP = 64, 140


def preprocess(img: Image.Image) -> np.ndarray:
    """Center-crop to CROP x CROP, resize to SIZE x SIZE, return HxWx3 uint8."""
    w, h = img.size
    left, top = (w - CROP) // 2, (h - CROP) // 2
    img = img.convert("RGB").crop((left, top, left + CROP, top + CROP))
    return np.asarray(img.resize((SIZE, SIZE), Image.BICUBIC))


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from tqdm import tqdm

    raw = Path(snapshot_download(MIRROR, repo_type="dataset", allow_patterns="data/*.parquet",
                                 local_dir=ROOT / "raw"))
    files = sorted(raw.glob("data/*.parquet"))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    out = np.lib.format.open_memmap(ARRAY, mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))

    i = 0
    with tqdm(total=n, desc="preprocess") as bar:
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1000, columns=["image"]):
                for item in batch.column("image").to_pylist():  # {"bytes": ..., "path": ...}
                    out[i] = preprocess(Image.open(io.BytesIO(item["bytes"])))
                    i += 1
                    bar.update()
    out.flush()
    print(f"saved {n} faces to {ARRAY}")


class CelebA64(torch.utils.data.Dataset):
    """Faces as float tensors in [-1, 1], shape 3x64x64, randomly flipped left-right."""

    def __init__(self, flip=True):
        if not ARRAY.exists():
            raise SystemExit(f"{ARRAY} not found: run `uv run data.py` first")
        self.x = np.load(ARRAY, mmap_mode="r")
        self.flip = flip

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.x[i])).permute(2, 0, 1).float() / 127.5 - 1
        if self.flip and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x


class FakeData(torch.utils.data.Dataset):
    """Random images with the same shape, for checking that the code runs (`--fake`)."""

    def __len__(self):
        return 256

    def __getitem__(self, i):
        return torch.rand(3, SIZE, SIZE) * 2 - 1


def batches(batch_size, fake=False):
    """Endless stream of training batches."""
    dataset = FakeData() if fake else CelebA64()
    loader = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True, drop_last=True,
                                         num_workers=0 if fake else 4, persistent_workers=not fake)
    while True:
        yield from loader


if __name__ == "__main__":
    prepare()
