# Feature examples and split checks

The files contain integer feature sequences for one-second examples. No waveforms, original paths, file names, speaker IDs or recording IDs are included. The data cover ER 0.1 to 0.5 in separate folders. Each folder is intended to be inspected on its own.

## Use with the original training script

We split five combined `.pkl` files into 35 compressed `.npz` shards. Five more shards contain external examples converted separately from text files. Each rate has five training shards, two validation shards and one external shard. Run these commands from the repository root.

```bash
python review_examples/verify_data.py
python review_examples/prepare.py --er 0.5
```

The second command writes `review_examples/generated/example_0.5.pkl` locally. It restores the six arrays in the order expected by `get_alter_loaders` in [the training script](../model_dasm_DomainGap.py). Their order is training features and labels, validation features and labels, then training and validation algorithm IDs. Numeric values and row order are preserved. This does not restore the original pickle byte stream.

The [one-update demo](../README.md) uses `--demo`. It selects the first four training and two validation rows for each algorithm and class, retaining their relative order. For the entire supplied split at ER 0.5, run the preparation command above without `--demo` and use `--dataset_id example_0.5` in the training command. This runs more than one update. For other rates, change both the dataset ID and `--embedding_rate`. Use only the locally generated pickle with the training script. Regenerating a given ID replaces its previous local example.

## Layout

| Split | Origin | Purpose |
| --- | --- | --- |
| `train` | First feature and label pair of the source file, with the corresponding domain IDs | Exercise the training update |
| `heldout` | Second feature and label pair, with the corresponding domain IDs | Exercise the internal validation loader |
| `external` | Separate text feature files for each algorithm, ER and binary class | Inspect the external evaluation interface |

The five files in `combined_multi_mid` each contain an 80% training and 20% validation partition. This package preserves the supplied assignments, row order, labels and domain IDs. No examples were resampled, exchanged between partitions or deduplicated. The external examples come from `model_test_small` and are counted separately.

| ER | Train | Heldout | External | Train rows per algorithm and class | Heldout rows per algorithm and class |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 40,000 | 10,000 | 80 | 5,000 | 1,250 |
| 0.2 | 40,000 | 10,000 | 80 | 5,000 | 1,250 |
| 0.3 | 40,000 | 10,000 | 80 | 5,000 | 1,250 |
| 0.4 | 40,000 | 10,000 | 80 | 5,000 | 1,250 |
| 0.5 | 40,000 | 10,000 | 80 | 5,000 | 1,250 |

Each external group contains 10 cover and 10 stego rows per algorithm at each ER. These examples are too small to estimate benchmark accuracy reliably. One error changes a single algorithm's external accuracy at one ER by five percentage points.

## Loading

```python
from review_examples.features import load, model_input

x, y, domain = load("0.5", "train")
print(x.shape, y.shape, domain.shape)  # (40000, 100, 7), (40000, 2), (40000,)
print((domain == y[:, 0]).all())       # True
binary = y[:, 1]
inputs = model_input(x)                # replace -1 with index 200
xe, ye, de = load("0.5", "external")
print(xe.shape, ye.shape, de.shape)    # (80, 100, 7), (80, 2), (80,)
```

Each archive in `data/er_*/` contains numeric NumPy arrays. Read with `allow_pickle=False`. Features are packed losslessly as signed 16-bit integers. The two label columns and the separate algorithm vector are 64-bit integers. Concatenating numbered shards in order reconstructs each partition with every row in its original order, including duplicates.

| Field | Meaning |
| --- | --- |
| `x` | N examples × 100 frames × 7 integer features |
| `domain` and `y[:, 0]` | 0 QIM, 1 PMS, 2 LSB, 3 AHCM |
| `y[:, 1]` | 0 cover, 1 stego |

## Exact overlap

Run `python review_examples/verify_data.py` to compute SHA-256 over each model input after replacing −1 with 200. Counts below are distinct matching feature sequences, regardless of class and domain. Multiple rows may have the same sequence.

| ER | Train ∩ heldout | Train ∩ external | Heldout ∩ external | Unique external inputs out of 80 |
| --- | ---: | ---: | ---: | ---: |
| 0.1 | 25 | 1 | 1 | 70 |
| 0.2 | 26 | 0 | 0 | 70 |
| 0.3 | 29 | 0 | 0 | 70 |
| 0.4 | 26 | 0 | 0 | 70 |
| 0.5 | 26 | 0 | 0 | 79 |

The training and validation sets share 25 to 29 distinct model inputs per ER. At ER 0.1 the external examples also share one distinct input with the training set and one with the validation set. The verification script prints pooled overlaps as well. Keep rates separate when inspecting the example splits.

Exact matching cannot establish speaker or recording independence. Different derivatives of the same recording may have different features. These counts apply only to this example distribution. They do not establish the split properties of the full experiments.
