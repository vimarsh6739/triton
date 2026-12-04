"""Read the official MovieLens 100K split and encode its sparse indices."""

import hashlib
import zipfile

import numpy as np
import torch


ARCHIVE_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
WEEK = 7 * 24 * 60 * 60


def load_ratings(archive, device="cuda", *, center_dtype=torch.float32):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the GroupLens ml-100k.zip archive")
    with zipfile.ZipFile(archive) as z:
        splits = []
        for name in ("u1.base", "u1.test"):
            with z.open("ml-100k/" + name) as f:
                splits.append(torch.from_numpy(np.loadtxt(f, dtype=np.int64)).to(device))
    train, test = splits
    train_mean = train[:, 2].double().mean().item()
    first_week = (train[:, 3] // WEEK).min().item()

    def encode(split):
        indices = [split[:, 0] - 1, split[:, 1] - 1, split[:, 3] // WEEK - first_week]
        return [a.int().contiguous() for a in indices], (split[:, 2].to(center_dtype) - train_mean).float()

    return encode(train), encode(test), train_mean
