# ExRiskGNN

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2%2Bcu121-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.0.3-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Official implementation of the **AAAI** paper:

> **ExRiskGNN: Mitigating Self-Support Bias for Robust Graph Learning against Structural Attacks**
> <!-- TODO: Fill in the final author list and paper/arXiv URL after camera-ready publication -->

ExRiskGNN addresses **self-support bias** in edge-risk estimation. When an
observed edge is evaluated on a graph that still contains that edge, the edge
can artificially strengthen the evidence used to judge itself. ExRiskGNN
instead estimates edge risk after excluding the target edge, purifies the
attacked graph using the resulting risk signal, and propagates residual edge
risk to node risk for loss reweighting.

![Overview of ExRiskGNN](framework.png)

## Code and Dataset Links

- **Official Code Repository**: https://github.com/zjr0113/ExRiskGNN
- **Bundled Benchmark Datasets**: https://github.com/zjr0113/ExRiskGNN/tree/main/data
- **Upstream Public Dataset Sources** (full mapping in [`data/README.md`](data/README.md)):
  - Cora & CiteSeer (`.npz`): https://github.com/danielzuegner/gnn-meta-attack/tree/master/data (via [DeepRobust](https://github.com/DSE-MSU/DeepRobust))
  - ACM (`acm.zip`): https://github.com/ChandlerBang/Pro-GNN/tree/master/other_datasets
  - PubMed (`ind.pubmed.*`): https://github.com/tkipf/gcn/tree/master/gcn/data

## Repository Layout

```text
.
├── attack/                    # Structural and node-injection attack generation
├── configs/                   # Protocol documentation records (paper & NIPA)
├── data/                      # Bundled Cora, CiteSeer, ACM, and PubMed datasets
├── module1/                   # Edge-excluded risk estimation and graph purification
├── module2/                   # Residual edge-risk to node-risk propagation
├── scripts/                   # End-to-end reproduction scripts
├── third_party/               # Minimal pinned DeepRobust NIPA subset and license
├── framework.png              # Overview of the ExRiskGNN workflow
├── ATTACKS.md                 # Attack scope, generation details, and provenance
├── LICENSE                    # MIT License
├── requirements.txt           # Pinned Python dependencies
├── arguments.py               # ExRiskGNN training arguments
├── data_load.py               # Dataset loading and fixed 10/10/80 LCC splits
├── early_stop.py              # Validation-based early stopping
├── models.py                  # Two-layer GCN backbone
├── train.py                   # Node-risk-aware robust training
└── utils.py                   # Seeding, accuracy, and adjacency normalization
```

Generated attacked graphs (`attacks/`), intermediate defense tensors (`gw2/`),
checkpoints, and logs (`logs/`) are excluded from version control and produced
automatically during execution.

## Environment

The reference experiments were run with **Python 3.10**, **PyTorch 2.2.2
(CUDA 12.1)**, **PyTorch Geometric 2.0.3**, and **DeepRobust 0.2.11** on an
NVIDIA GeForce RTX 2080 Ti GPU.

```bash
conda create -n exriskgnn python=3.10 -y
conda activate exriskgnn

# 1. Install PyTorch 2.2.2 matching CUDA 12.1
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 2. Install torch-sparse matching PyTorch 2.2.2 + CUDA 12.1
pip install torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.2.2+cu121.html

# 3. Install remaining pinned dependencies
pip install -r requirements.txt
```

If you use a different CUDA version or CPU-only setup, install the matching
PyTorch and `torch-sparse` wheels from the official
[PyTorch](https://pytorch.org/get-started/previous-versions/) and
[PyTorch Geometric](https://data.pyg.org/whl/) indices before running
`pip install -r requirements.txt`.

## Data

All four public benchmark datasets (**Cora**, **CiteSeer**, **ACM**, and
**PubMed**) are bundled under [`data/`](data/) in the formats expected by
`deeprobust==0.2.11`, so standard runs work out of the box without network
downloads. `data_load.py` keeps the largest connected component and applies a
fixed, stratified 10%/10%/80% train/validation/test split (`split_seed=15`).
See [`data/README.md`](data/README.md) for file mappings and upstream dataset
sources.

## Quick Start

### 1. Run a single setting

```bash
bash scripts/run_one_setting.sh cora mettack 0.10
```

Each run executes four stages:

1. Generate one fixed attacked graph (`attack.generate`).
2. Estimate edge risk with edge exclusion and construct the purified graph (`module1.hetero_ppr_refine`).
3. Propagate residual edge risk to node risk (`module2.refine`).
4. Train the two-layer GCN over five independent defense-training runs (`train.py`).

At completion, the terminal prints per-trial validation/test accuracy and:

```text
[FINAL RESULT] Average Accuracy: <mean> ± <standard deviation>
Summary: logs/<dataset>/<attack>/<setting>/exriskgnn_train_summary.json
```

To reuse an already generated attacked graph, set `GENERATE_ATTACK=0`:

```bash
GENERATE_ATTACK=0 bash scripts/run_one_setting.sh cora mettack 0.10
```

### 2. Run paper experiment grids

Main 36-setting structural-attack grid (Cora, CiteSeer, ACM × DICE, Random,
Metattack, PGD × 10%, 15%, 20%):

```bash
bash scripts/run_main_grid.sh
```

Additional paper settings:

```bash
# Large-graph evaluation on PubMed (DICE & Random at 5%–20%)
bash scripts/run_pubmed_grid.sh

# Defense-aware adaptive PGD on Cora & CiteSeer (auto-generates prerequisite PGD graphs if missing)
bash scripts/run_adaptive_grid.sh

# Node-injection evaluation (NIPA on Cora & CiteSeer at 1% and 2%)
bash scripts/run_nipa_setting.sh cora 0.01
bash scripts/run_nipa_setting.sh cora 0.02
bash scripts/run_nipa_setting.sh citeseer 0.01
bash scripts/run_nipa_setting.sh citeseer 0.02
```

> **Note on runtime and parameters:** Metattack, PGD, adaptive PGD, and
> edge-excluded propagation are computationally intensive. The scripts resolve
> the recorded dataset/attack/budget defaults from `attack/utils.py` (and
> `scripts/run_nipa_setting.sh` for NIPA). Do not add global training overrides
> to the grid scripts, as a subset of settings uses validation-selected
> per-setting parameters recorded in `attack/utils.py`. Every run logs its
> resolved hyperparameters and five trial accuracies to `logs/`.

### 3. Clean-graph and ablation examples

The entry points also support clean-graph and component-ablation runs directly:

```bash
# Clean graph (no attack) with ExRiskGNN
python -m module1.hetero_ppr_refine --dataset cora --attack none --ptb_rate 0.0 --artifact_tag cora_clean
python -m module2.refine --dataset cora --attack none --ptb_rate 0.0 --artifact_tag cora_clean
python train.py --dataset cora --attack none --ptb_rate 0.0 --artifact_tag cora_clean --num_trials 5

# Undefended GCN baseline on an attacked graph (--raw_graph)
python train.py --dataset cora --attack mettack --ptb_rate 0.10 --raw_graph --num_trials 5

# Ablation: disable edge exclusion in Stage 1 (--no-struct_ppr_edge_exclusion)
python -m module1.hetero_ppr_refine --dataset cora --attack mettack --ptb_rate 0.10 --artifact_tag cora_mettack_r0p10_noex --no-struct_ppr_edge_exclusion
python -m module2.refine --dataset cora --attack mettack --ptb_rate 0.10 --artifact_tag cora_mettack_r0p10_noex --no-struct_ppr_edge_exclusion
python train.py --dataset cora --attack mettack --ptb_rate 0.10 --artifact_tag cora_mettack_r0p10_noex --num_trials 5

# Ablation: Stage 1 only (disable Stage 2 node-risk loss reweighting)
python train.py --dataset cora --attack mettack --ptb_rate 0.10 --artifact_tag cora_mettack_r0p10_s15 --trust_gate_mode none --num_trials 5
```

## Mapping from Paper to Code

| Paper component | Implementation |
| --- | --- |
| Edge-excluded heterogeneous edge-risk estimation | `module1/hetero_ppr_refine.py` |
| Edge-risk-guided graph purification | `module1/hetero_ppr_refine.py` |
| Residual edge-risk-aware node-risk estimation | `module2/refine.py` |
| Node-risk-aware supervised loss | `train.py` |
| DICE, Random, Metattack, PGD, adaptive PGD | `attack/generate.py`, `attack/methods.py` |
| NIPA node injection | `attack/injection/nipa_test.py` |

## Evaluation Protocol

- **Main datasets**: Cora, CiteSeer, and ACM.
- **Main attacks**: DICE, Random, Metattack, and PGD at perturbation rates 10%, 15%, and 20%.
- **Large-graph evaluation**: PubMed under DICE and Random at 5%, 10%, 15%, and 20%.
- **Node-injection evaluation**: NIPA on Cora and CiteSeer at 1% and 2%.
- **Adaptive evaluation**: defense-aware adaptive PGD on Cora and CiteSeer at 10%, 15%, and 20%.
- **Metric**: node-classification accuracy (population mean ± population std) over five independent defense-training runs on the same fixed attacked graph.
- **Default classifier**: two-layer GCN with hidden dimension 32, dropout 0.5, learning rate 0.01, and weight decay $5\times 10^{-4}$ (the NIPA adapter uses the official 16-hidden-unit victim setting).

Protocol summaries are documented in `configs/paper_protocol.json` and
`configs/nipa_protocol.json` (the scripts read runtime defaults from
`attack/utils.py` and `scripts/run_nipa_setting.sh`). Exact last-decimal
agreement is not guaranteed across CUDA, PyTorch, sparse-kernel, and GPU
hardware versions.

## Baselines and Third-Party Code

- External defense baselines evaluated in the paper are omitted from this
  repository and can be obtained from their official repositories and
  [DeepRobust](https://github.com/DSE-MSU/DeepRobust).
- DICE, Random, Metattack, and PGD are invoked via the installed `deeprobust`
  package.
- Only NIPA uses a minimal pinned source subset from DeepRobust (`0.2.11`) for
  reproducibility; its provenance and upstream MIT license are preserved under
  [`third_party/`](third_party/SOURCES.md). See [`ATTACKS.md`](ATTACKS.md) for
  full attack details.

## Citation

If you find this repository helpful in your research, please cite our paper:

```bibtex
@inproceedings{exriskgnn,
  title     = {ExRiskGNN: Mitigating Self-Support Bias for Robust Graph Learning against Structural Attacks},
  author    = {<Author List>},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party code
under `third_party/nipa_deeprobust_original/` retains its original MIT license
from [DeepRobust](https://github.com/DSE-MSU/DeepRobust).
