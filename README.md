# DASM: Domain-Aware Sharpness Minimization

Paper companion repository for:

> **DASM: Domain-Aware Sharpness Minimization for Multi-Domain Voice Stream Steganalysis**

## Try the included examples

The [example data guide](review_examples/DATA.md) describes five embedding rates, their split counts, and exact feature overlap. Each rate includes 40,000 training rows, 10,000 validation rows and 80 separate external examples. These integer features support code inspection and a short CPU run. They do not reproduce the paper's accuracy estimates or establish the split properties of the full corpus.

From the repository root, use Python 3.11 and NumPy to verify all 40 compressed archives and prepare a balanced example with 32 training rows and 16 validation rows.

```bash
python -m pip install numpy
python review_examples/verify_data.py
python review_examples/prepare.py --er 0.5 --demo
```

Install the demo dependencies, run one update through the original Transformer training entry point, then run the ADGM tests.

```bash
python -m pip install torch matplotlib tqdm scikit-learn
python model_dasm_DomainGap.py --device cpu --steg_algorithm Transformer --use_dasm --use_contrast --contrast_tau 0.1 --data_root review_examples/generated --dataset_id demo_0.5 --embedding_rate 0.5 --batch_size 32 --epochs 1 --domain_test_interval 0 --eval_step 0 --result_path review_examples/generated/results
python -m unittest discover -s tests -v
```

Both validation and the target monitor use the same 16 held-out rows here because all four algorithms are selected for both. This is a loader and optimization check. The 80 external rows are read separately as shown in the [guide](review_examples/DATA.md). The tests exercise the current implementation and do not identify the version used for any historical checkpoint.

### Implementation guide

See [One DASM update](docs/IMPLEMENTATION.md) for a worked example of DSCL pairs and a pass-by-pass account of which ADGM quantities receive gradients.

- **Labels and DSCL.** The first label column identifies the source algorithm group for both cover and stego. The second is the binary target. In [domain_contrastive_loss](optimizers_collection/DASM/dasm.py), positives have matching algorithm IDs and exclude the anchor. A cover and stego in the same group can therefore be positives.
- **ADGM.** In [DomainCenterTracker](model_dasm_DomainGap.py), the clean pass updates the moving averages once with detached features. The loss uses current batch distances from the pooled cover center to each active stego center. Both the distances and their maximum carry gradients. The temperature and weights use detached values. The perturbed pass recomputes the live distances and maximum without updating the moving averages.
- **Checks.** See [gradient tests](tests/test_adgm_gradient_flow.py) and [edge cases](tests/test_adgm_edge_cases.py). The commands above use the existing model and optimizer.

## Repository goal

This repository is organized as a **paper companion snapshot**. The goal is to preserve:

- the core DASM implementation,
- the baseline comparison code,
- the scripts used to generate the paper's analysis,
- and the static reference outputs (figures / tables / metrics) already stored in the repository.

This repo is **not** being turned into a large framework. Cleanup work is intentionally minimal and focused on:

- removing hardcoded machine-specific paths,
- clarifying reproducibility surfaces,
- documenting datasets / checkpoints / commands,
- and consolidating duplicated code trees.

## Install

1. Create a Python environment (Python 3.10+ recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

> Note: install a matching PyTorch build for your CUDA / CPU environment first if needed.

## Main entrypoints

### DASM training

```bash
python model_dasm_DomainGap.py --help
```

### Domain generalization baselines

```bash
python model_domain_generalization.py --help
```

### Analysis

```bash
python domain_gap_calculator.py --help
python model_dasm_tsne.py --help
python sharpness_analysis.py --help
python hessian/hessian_analysis.py --help
python optimizers_collection/DASM/dasm_ablation.py --help
```

### Experiment registry

The historical experiment command set is kept in:

```bash
bash -n run.sh
```

`run.sh` is treated as an experiment registry / paper command log. Its structure should remain stable.

## Data layout

The [included examples](review_examples/DATA.md) use numeric NumPy archives. The original scripts expect locally supplied PKL files at the following paths:

- `dataset/model_train/*.pkl` — combined multi-domain training PKL files for multiple embedding rates
- `dataset/model_test/**/pklfile/*.pkl` — algorithm-specific test PKL files

If you place data elsewhere, use the environment variables or explicit CLI flags introduced during cleanup.

## Checkpoints and paper evidence

### Static paper evidence directories

The original project uses these output paths. Some are absent from the review snapshot:

- `figures/`
- `tsne_results/`
- `domain_gap_results/`
- `sharpness_analysis/`
- `table_confident_level/`
- `performance/`

### Checkpoints

The full training checkpoints are external dependencies. The following are example paths:

- `models_collection/Transformer/**/model_best_*.pth.tar`
- `models_collection/dasm_domain_gap/**/model_best_*.pth.tar`
- `table_confident_level/best_weight_confident/*.pth.tar`

### Runtime assets

FS-MDP depends on lookup tables stored in:

- `models_collection/wordTable/table_best_chinese.pth`
- `models_collection/wordTable/table_best_english.pth`

The anonymous ZIP contains Git LFS pointers for these two tables. FS-MDP requires the actual table files. The Transformer example above does not use them.

## Reproducibility docs

- `docs/PAPER_CRITICAL_SURFACE.md`
- `docs/PAPER_MAPPING.md`
- `docs/EXTERNAL_DEPS.md`

## Quick orientation

- `optimizers_collection/DASM/dasm.py` — DASM optimizer core
- `model_dasm_DomainGap.py` — main DASM training script
- `models_collection/*/runner.py` — baseline comparison surfaces
- `sharpness_analysis.py` / `domain_gap_calculator.py` / `model_dasm_tsne.py` / `hessian/` — paper analysis surfaces

## Notes

- The root tree is the intended live tree.
- `dasm_code/` is treated as a duplicate tree that should not remain live after cleanup.
- Cleanup must not change algorithmic logic, training semantics, metric definitions, or paper evidence outputs.
