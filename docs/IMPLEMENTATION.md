# One DASM update

This guide follows the Transformer path in [train_model](../model_dasm_DomainGap.py) with `--use_dasm --use_contrast`. The [CPU example](../README.md#try-the-included-examples) runs a single update. It uses the same batch in both forward passes.

## Labels and positive pairs

The [input format](../review_examples/DATA.md) stores two labels per example. The source group is QIM (0), PMS (1), LSB (2) or AHCM (3). For a cover example this ID records which group supplied the example. The binary target is cover (0) or stego (1).

| Component | How it groups examples |
| --- | --- |
| Cross-entropy | Predicts the binary target. |
| DSCL | Pairs an anchor with every other sample from its source group. Other groups supply negatives. |
| ADGM | Pools all covers into one center and computes a separate stego center for each active group. |

For example, a QIM-group cover and a QIM stego are DSCL positives. A QIM-group cover and a PMS-group cover are DSCL negatives. The binary target does not enter the pair mask. The classifier uses only the input features at inference.

[domain_contrastive_loss](../optimizers_collection/DASM/dasm.py) normalizes feature vectors and excludes self-pairs. It skips anchors without a positive. With `normalize=True`, it divides the per-anchor losses by their detached mean plus a small constant. The reported mean can therefore be near one while the loss still contributes a gradient.

## ADGM and gradient flow

To make the gradient path in Algorithm 1 and Section 4.3 explicit, we distinguish two distances. Both measure Euclidean distance between a stego center and the pooled cover center.

| Quantity | Clean pass | Perturbed pass | Carries gradients? |
| --- | --- | --- | --- |
| Moving centers | Update once from detached features with momentum 0.9 | Read the same state | No |
| Distance used for weighting | Read the moving centers | Read the same moving centers | No |
| Temperature and weights | Compute from the weighting distances | Recompute from the same state | No |
| Batch centers and distances | Compute from current features | Recompute from perturbed features | Yes |
| Largest batch distance | Take the maximum over active groups | Recompute the maximum | Yes |

In [DomainCenterTracker](../model_dasm_DomainGap.py), `compute_adaptive_gap_loss` updates the moving centers and supplies diagnostics. The training loop discards its first return value. The scalar added to the objective comes from `compute_live_gap_loss` in each pass.

Across the active groups, let `g` denote the vector of weighting distances and `d` the vector of current batch distances, in the same order. When a moving distance is unavailable, the corresponding detached batch distance supplies the weight input.

```python
tau = g.std(unbiased=False) + 1e-6
w = torch.softmax(-g / tau, dim=0)
gap_loss = 1 - (w * d).sum() / (d.max() + 1e-6)
```

ADGM contributes zero if the batch contains no covers, fewer than two stego groups, or a maximum batch distance below `1e-6`. The ratio measures relative separation. Minimizing it alone does not guarantee that every absolute distance grows.

## Perturbation and update

1. Compute cross-entropy, DSCL and ADGM on the clean batch. Backpropagate their sum. [DASM.first_step](../optimizers_collection/DASM/dasm.py) saves the parameters, perturbs them along the normalized gradient with radius `rho`, and clears the gradients.
2. Run the model again on the same inputs. Recompute all three terms as described above and backpropagate their sum at the perturbed parameters.
3. [DASM.second_step](../optimizers_collection/DASM/dasm.py) restores the original parameters and calls Adam with the second gradient.

## Checks

Run `python -m unittest discover -s tests -v` from the repository root. The [gradient tests](../tests/test_adgm_gradient_flow.py) check differentiability, the change in the feature gradient on a synthetic batch, and perturbation scaling. The [edge-case tests](../tests/test_adgm_edge_cases.py) check when ADGM should be skipped. These checks concern the implementation. Benchmark accuracy and generalization require separate experiments.
