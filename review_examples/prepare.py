"""Create a local six-array input for the existing DASM training entry point."""

import argparse
from pathlib import Path
import pickle

import numpy as np

from features import RATES, load


def select_examples(arrays, per_group):
    """Take the first few rows of each group, preserving their relative order."""
    _, y, domain = arrays
    selected = []
    for algorithm in range(4):
        for label in (0, 1):
            indices = np.flatnonzero((domain == algorithm) & (y[:, 1] == label))
            if len(indices) < per_group:
                raise ValueError("Missing examples for a domain/class pair")
            selected.extend(indices[:per_group])
    selected.sort()
    return tuple(a[selected] for a in arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--er", choices=RATES, default="0.5")
    parser.add_argument("--demo", action="store_true", help="Use 32 training and 16 validation rows.")
    args = parser.parse_args()
    train = load(args.er, "train")
    heldout = load(args.er, "heldout")
    if args.demo:
        train = select_examples(train, 4)
        heldout = select_examples(heldout, 2)
    x_train, y_train, d_train = train
    x_val, y_val, d_val = heldout
    dataset_id = ("demo_" if args.demo else "example_") + args.er
    folder = Path(__file__).resolve().parent / "generated"
    folder.mkdir(exist_ok=True)
    path = folder / (dataset_id + ".pkl")
    arrays = (x_train, y_train, x_val, y_val, d_train, d_val)
    with path.open("wb") as out:
        pickle.dump(arrays, out, protocol=4)
    print(f"{path.name} contains {len(x_train)} training and {len(x_val)} validation rows.")
    print(f"--data_root review_examples/generated --dataset_id {dataset_id} --embedding_rate {args.er}")


if __name__ == "__main__":
    main()
