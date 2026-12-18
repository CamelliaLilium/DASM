"""Load losslessly packed feature examples. Requires only NumPy."""

from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
DOMAINS = ("QIM", "PMS", "LSB", "AHCM")
RATES = ("0.1", "0.2", "0.3", "0.4", "0.5")
SPLITS = ("train", "heldout", "external")


def load(rate, split):
    """Return x[N,100,7], y[N,2] and domain[N], in source order within each PKL split."""
    if rate not in RATES or split not in SPLITS:
        raise ValueError((rate, split))
    folder = DATA / f"er_{rate}"
    paths = sorted(folder.glob(f"{split}_*.npz"))
    expected = {"train": 40000, "heldout": 10000, "external": 80}[split]
    shards = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x, y, d = z["x"], z["y"], z["domain"]
        n = len(x)
        if x.shape != (n, 100, 7) or y.shape != (n, 2) or d.shape != (n,):
            raise ValueError(f"Invalid shape in {path.name}")
        if x.dtype != np.int16 or x.min() < -1 or x.max() > 255:
            raise ValueError(f"Invalid features in {path.name}")
        if (
            not np.array_equal(y[:, 0], d)
            or not np.isin(d, range(4)).all()
            or not np.isin(y[:, 1], (0, 1)).all()
        ):
            raise ValueError(f"Invalid labels in {path.name}")
        shards.append((x, y, d))
    if sum(len(s[0]) for s in shards) != expected:
        raise ValueError(
            f"Missing or unexpected rows for ER {rate}, {split}. Check data/SHA256SUMS."
        )
    return tuple(np.concatenate(arrays) for arrays in zip(*shards))


def model_input(x):
    return np.where(x == -1, 200, x).astype(np.uint8)
