"""Check data integrity, balance and exact feature matches without running a model."""

from collections import Counter
import hashlib
from features import DATA, RATES, SPLITS, load, model_input


def fingerprints(x):
    return [hashlib.sha256(row.tobytes()).digest() for row in model_input(x)]


def audit():
    files = set()
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        path = DATA / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        files.add(path)
    if files != set(DATA.rglob("*.npz")):
        raise ValueError("Unexpected or missing shards")
    print(f"Verified {len(files)} archives.")
    pooled = {k: set() for k in SPLITS}
    print("ER    Train   Heldout   External   T/H   T/E   H/E   Unique external")
    for rate in RATES:
        rows, sets = [], []
        for split in SPLITS:
            x, y, d = load(rate, split)
            counts = Counter(zip(d.tolist(), y[:, 1].tolist()))
            if len(counts) != 8 or set(counts.values()) != {len(x) // 8}:
                raise ValueError(f"Unexpected group counts at {rate} in {split}")
            groups = set(fingerprints(x))
            sets.append(groups)
            rows.append(len(x))
            pooled[split].update(groups)
        t, h, e = sets
        print(
            f"{rate} {rows[0]:7} {rows[1]:9} {rows[2]:10} {len(t&h):5} "
            f"{len(t&e):5} {len(h&e):5} {len(e):17}"
        )
    t, h, e = (pooled[k] for k in SPLITS)
    print(
        "Distinct matched inputs across all five rates (T/H, T/E, H/E):",
        len(t & h),
        len(t & e),
        len(h & e),
    )
    print("T/H, T/E and H/E count distinct identical model inputs shared by the two splits.")
    print("Exact matches cannot establish speaker or recording disjointness.")


if __name__ == "__main__":
    audit()
