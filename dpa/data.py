"""Training data as NumPy arrays, one file per sample.

<root>/<name>.npy holds one sample, [C, H, W] for images or [C, T, H, W] for videos, with values in [-1, 1].
An optional <root>/<name>.mask.npy marks its valid pixels ([1, ...] or [C, ...], nonzero = valid); without it every
pixel counts. Converting a dataset to this layout (normalization, channel order) is up to the user.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ArrayDataset(Dataset):
    """Samples of `root`, cropped to `crop` ((H, W), or (T, H, W) for videos) at random positions when train is
    True and at the center otherwise. channels: the expected number of channels."""

    def __init__(self, root: str, channels: int, video: bool, crop: list[int] | None = None, train: bool = True,
                 limit: int | None = None):
        self.files = sorted(f for f in Path(root).glob("*.npy") if not f.name.endswith(".mask.npy"))
        if not self.files:
            raise FileNotFoundError(f"no .npy samples in {root}")
        if limit:
            self.files = self.files[:limit]
        self.channels, self.video, self.train = channels, video, train
        self.crop = list(crop) if crop else None
        if self.crop and len(self.crop) != (3 if video else 2):
            raise ValueError(f"crop must be {'(T, H, W)' if video else '(H, W)'}, got {crop}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        x = np.load(f, mmap_mode="r")
        if x.ndim != (4 if self.video else 3) or x.shape[0] != self.channels:
            raise ValueError(f"{f}: expected [{self.channels}, {'T, ' if self.video else ''}H, W], got {x.shape}")
        mf = f.with_name(f.name[:-4] + ".mask.npy")
        m = np.load(mf, mmap_mode="r") if mf.exists() else None
        if m is not None and (m.shape[1:] != x.shape[1:] or m.shape[0] not in (1, x.shape[0])):
            raise ValueError(f"{mf}: shape {m.shape} does not fit the sample {x.shape}")
        if self.crop:
            sl = [slice(None)]
            for size, n in zip(self.crop, x.shape[1:]):
                if size > n:
                    raise ValueError(f"{f}: crop {self.crop} is larger than the sample {x.shape[1:]}")
                o = np.random.randint(0, n - size + 1) if self.train else (n - size) // 2
                sl.append(slice(o, o + size))
            x, m = x[tuple(sl)], (m[tuple(sl)] if m is not None else None)
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        mask = (torch.from_numpy(np.ascontiguousarray(m)) != 0) if m is not None else torch.ones(1, *x.shape[1:],
                                                                                                 dtype=torch.bool)
        return {"x": x, "mask": mask}
