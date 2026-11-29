"""CelebA faces at 64x64, with their 40 attribute labels (Smiling, Eyeglasses, Male, ...).

`uv run python -m guidance.data` prepares the data once: downloads the 202,599
aligned faces with their labels (1.4 GB, from the tpremoli/CelebA-attrs mirror on
Hugging Face), crops and shrinks them exactly like shared/data.py, and saves
  data/celeba64_labelled.npy   the faces, uint8 (N, 64, 64, 3)       (2.5 GB)
  data/celeba64_attrs.npy      the labels, int8 (N, 40), 1 = has it, 0 = doesn't
  data/celeba64_attrs.txt      the 40 attribute names, one per line, in column order
The faces are in CelebA's own order (000001.jpg ... 202599.jpg).
"""

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).parent.parent / "data"
IMAGES, ATTRS, NAMES = DATA / "celeba64_labelled.npy", DATA / "celeba64_attrs.npy", DATA / "celeba64_attrs.txt"


def load(attrs, fake=False):
    """(faces, labels): faces uint8 (N, 64, 64, 3), labels int8 (N, len(attrs)) of 0/1,
    one column per attribute name in `attrs` (names as in data/celeba64_attrs.txt).
    fake=True gives 256 random images with random labels, for checking that code runs."""
    if fake:
        return (torch.randint(0, 256, (256, 64, 64, 3), dtype=torch.uint8),
                torch.randint(0, 2, (256, len(attrs)), dtype=torch.int8))
    if not IMAGES.exists():
        raise SystemExit("data/celeba64_labelled.npy not found: run `uv run python -m guidance.data` first")
    names = NAMES.read_text().split()
    labels = np.load(ATTRS)[:, [names.index(a) for a in attrs]]
    return torch.from_numpy(np.load(IMAGES)), torch.from_numpy(labels)


def get_batch(images, labels, n):
    """n random faces as floats in [-1, 1], shape (n, 3, 64, 64), half of them mirrored,
    and their labels as floats. Like shared.data.get_batch, but keeps the labels.
    (Mirroring doesn't change any of the attributes we use.)"""
    i = torch.randint(len(images), (n,))
    x = images[i].permute(0, 3, 1, 2).float() / 127.5 - 1
    flip = torch.rand(n) < 0.5
    x[flip] = x[flip].flip(-1)
    return x, labels[i].float()


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    folder = snapshot_download("tpremoli/CelebA-attrs", repo_type="dataset", allow_patterns="data/*.parquet")
    files = sorted(Path(folder).glob("data/*.parquet"))
    names = [c for c in pq.read_schema(files[0]).names if c not in ("image", "prompt_string")]
    faces, attrs, paths = [], [], []
    for file in files:
        table = pq.read_table(file)
        for item in table.column("image").to_pylist():
            # Same crop and resize as shared/data.py prepare() (copied: there it is inline, not a function).
            img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")  # 178 x 218
            left, top = (img.width - 140) // 2, (img.height - 140) // 2
            img = img.crop((left, top, left + 140, top + 140)).resize((64, 64), Image.BICUBIC)
            faces.append(np.asarray(img))
            paths.append(item["path"])
        attrs.append(np.stack([table.column(c).to_numpy() for c in names], axis=1))
        print(f"{len(faces)} faces")
    # The files are split train/test/validation; put everything back in CelebA's order.
    order = np.argsort(paths)
    attrs = (np.concatenate(attrs)[order] > 0).astype(np.int8)  # the labels are -1 / +1 -> 0 / 1
    DATA.mkdir(exist_ok=True)
    np.save(IMAGES, np.stack(faces)[order])
    np.save(ATTRS, attrs)
    NAMES.write_text("\n".join(names) + "\n")


if __name__ == "__main__":
    prepare()
