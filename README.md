# Input-Layer Starvation: Why Per-Layer Pruning Breaks IoT Intrusion Detectors

Code, notebooks and result tables for the preprint
[arXiv:2609.30729](https://arxiv.org/abs/2609.30729) by Md Anas Biswas, School of Computing, University of
Portsmouth. The preprint's results are at commit `a0559c6` on `main`.

## In short

Pruning makes a model smaller by setting its smallest weights to zero. The usual recipe removes the same share of
weights from every layer. In the small two-layer convolutional detector studied here (CICIoT2023, 34 classes), the first
layer has only 192 weights, so at 80% sparsity it keeps 38. That starves the layer that reads the input.

- **What breaks.** Across five models, macro-F1 (the F1 score averaged over the 34 classes, so every class counts
  equally) falls from 0.542 to 0.271, and 17 of 34 classes are badly damaged.
- **Why.** After fine-tuning under that starved first layer, the running means of the first normalisation
  (BatchNorm) layer move, and the deployed model inherits them. The number of weights left is not the cause on its
  own: an MLP and a small transformer with the same number of weights or fewer lose at most 0.096.
- **How to prevent it.** Keep the first layer unpruned, or prune by one threshold across all layers (global
  pruning). At the same total sparsity the loss is then 0.013 and 0.014.
- **How to repair a pruned model.** Recompute the normalisation statistics on unlabelled training data, with no
  weight changed. The loss falls to 0.039, and the share of benign traffic flagged as an attack is 33 in 100,
  against 29 in 100 for the unpruned model.
- **Security cost.** On the attack types that per-layer pruning tends to break, chosen on validation data, the
  pruned detector gives 72 in 100 attacks a wrong label, the first-layer-protected detector 50 and the unpruned
  detector 47.

The pattern is repeated on TON_IoT.

## The notebooks

**Notebooks 30 to 48** are the Input-Layer Starvation study. Each writes its tables to `results/tables/comnet/`
under the file prefix shown.

| Notebook | Question | Result files |
|---|---|---|
| 30 | Does a simple law decide which classes collapse? | `law_test_*` |
| 31, 32 | Does the collapse appear in a transformer, at matched remaining weights? | `transformer_*`, `capacity_axis_combined.csv` |
| 33 | The same question for an MLP | `mlp_capacity_*`, `mlp_prune90_*` |
| 34 | Protecting the first layer and global pruning against per-layer pruning | `cnn_policy_*`, `cnn_global80_*` |
| 35 | Dose-response: first-layer sparsity against damage, with an MLP control | `input_starvation_*` |
| 36, 37 | Do surviving input channels carry the damage? | `live_channel_*`, `tap_distribution_*` |
| 38 | Replication on TON_IoT | `ton_starvation_*` |
| 39, 39b | Security consequence: attack types the pruned detector gets wrong | `threat_model_*`, `threat_model_v2_*` |
| 40 | What the fixes cost in model size and speed | `defence_*` |
| 41 | Gradual pruning with recovery | `gradual_*` |
| 42 | MLP input layer: covered features or live units? | `mlp_grid_*` |
| 43 | Effective rank of the first layer: one mediator for both architectures? | `effective_rank_*` |
| 44 | Sensitivity to how attack types are grouped into families | `mapping_sensitivity_*` |
| 45 | Does the onset depend on the number of filters? | `filter_sweep_*` |
| 46 | Four controls requested in review | `controls_*` |
| 47 | Normalisation displacement and recalibration | `recal_*` |
| 48 | Why small differences in the statistics cause a large collapse | `sensitivity_*` |

**Notebooks 00 to 13** and the unnumbered notebooks are the earlier diagnostic study on the same detectors:
data preparation and the frozen split (00), baselines (01), the compression matrix (02), trust measures, probes,
robustness, diagnostics and recovery (03 to 12), and a CPU deployment benchmark (13). Their outputs are under
`results/tables/baseline/`, `compression/`, `explain/`, `comnet/` and `results/figures/`.
`REPRODUCIBILITY.md` maps them to their code.

## Data

- CICIoT2023 (Canadian Institute for Cybersecurity):
  [unb.ca/cic/datasets/iotdataset-2023.html](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
- TON_IoT network data (UNSW Canberra):
  [research.unsw.edu.au/projects/toniot-datasets](https://research.unsw.edu.au/projects/toniot-datasets)

Notebook 00 downloads both from Kaggle mirrors into `data/raw/` on Google Drive. Raw data, model checkpoints and
credentials are not stored in this repository.

## Running

The notebooks were run on Google Colab with the repository on Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')

import os, sys
REPO = '/content/drive/MyDrive/IoT_Trust_Research/iot-trust-compression'
os.chdir(REPO)
sys.path.insert(0, REPO)
```

For a local copy:

```bash
git clone https://github.com/anasbiswas1/iot-trust-compression.git
cd iot-trust-compression
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-comnet.txt
```

Never put GitHub, Kaggle, cloud or API credentials in source files or notebooks (see `SECURITY.md`).

## Related repositories

- [trustworthiness-under-compression](https://github.com/anasbiswas1/trustworthiness-under-compression):
  an earlier conference study (IHCONCS 2026) on calibration and explanation faithfulness of compressed IoT
  intrusion detectors.
- [saber-ids](https://github.com/anasbiswas1/saber-ids): a later study of saliency, recovery and normalisation
  in pruned IoT detectors, split from this repository with its full history.

## Citation

```bibtex
@misc{biswas2026inputlayer,
  author        = {Biswas, Md Anas},
  title         = {Input-Layer Starvation: Why Per-Layer Pruning Breaks {IoT} Intrusion Detectors},
  year          = {2026},
  eprint        = {2609.30729},
  archivePrefix = {arXiv},
  note          = {Code: https://github.com/anasbiswas1/iot-trust-compression}
}
```
