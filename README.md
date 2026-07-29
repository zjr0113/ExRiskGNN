# ExRiskGNN

Anonymous reviewer release for **“ExRiskGNN: Mitigating Self-Support Bias for
Robust Graph Learning against Structural Attacks.”**

ExRiskGNN addresses self-support bias in edge-risk estimation. When an observed
edge is evaluated on a graph that still contains that edge, the edge can
artificially strengthen the evidence used to judge itself. ExRiskGNN instead
estimates edge risk after excluding the target edge, purifies the attacked
graph with the resulting risk signal, and propagates residual edge risk to node
risk for loss reweighting.

![Overview of ExRiskGNN](framework.png)

## Repository layout

```text
.
├── attack/                    # Structural and node-injection attack generation
├── configs/                   # Paper and NIPA protocol records
├── data/                      # Bundled Cora, CiteSeer, ACM, and PubMed files
├── module1/                   # Edge-excluded risk estimation and purification
├── module2/                   # Residual edge-risk to node-risk propagation
├── third_party/               # Minimal pinned NIPA source and license
├── scripts/                   # Reproduction entry points
├── framework.png              # Overview of the ExRiskGNN workflow
├── ATTACKS.md                 # Attack scope, generation, and provenance
├── arguments.py               # ExRiskGNN training arguments
├── data_load.py               # Dataset loading and fixed 10/10/80 splits
├── models.py                  # Two-layer GCN backbone
└── train.py                   # Node-risk-aware robust training
```

Generated attacked graphs, intermediate tensors, checkpoints, and logs are
intentionally excluded from version control.

## Environment

The reference environment uses Python 3.10, PyTorch 2.2.2, PyTorch Geometric
2.0.3, CUDA 12.1, and the package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch-sparse` must match the installed PyTorch and CUDA versions. If a regular
`pip install` cannot build it, install the matching wheel from the official
PyTorch Geometric wheel index before installing the remaining requirements.

## Data

The reviewer release bundles Cora, CiteSeer, ACM, and PubMed under `data/` in
the formats expected by DeepRobust, so the standard runs do not need to fetch
dataset files. `data_load.py` keeps the largest connected component and uses a
fixed, stratified 10%/10%/80% train/validation/test split with split seed 15.
See `data/README.md` for the file mapping.

## Quick start

Run one complete setting:

```bash
bash scripts/run_one_setting.sh cora mettack 0.10
```

The script performs four stages:

1. Generate one fixed attacked graph.
2. Estimate edge risk with edge exclusion and build the purified graph.
3. Propagate residual edge risk to node risk.
4. Train the two-layer GCN for five independent defense-training runs.

The terminal ends with per-trial validation and test accuracy followed by:

```text
[FINAL RESULT] Average Accuracy: <mean> ± <standard deviation>
Summary: logs/<dataset>/<attack>/<setting>/exriskgnn_train_summary.json
```

To reuse an existing attacked graph, set `GENERATE_ATTACK=0`:

```bash
GENERATE_ATTACK=0 bash scripts/run_one_setting.sh cora mettack 0.10
```

Run the 36-setting main structural-attack grid:

```bash
bash scripts/run_main_grid.sh
```

Additional paper settings:

```bash
bash scripts/run_pubmed_grid.sh
bash scripts/run_adaptive_grid.sh
bash scripts/run_nipa_setting.sh cora 0.01
```

These experiments are computationally expensive. Metattack, PGD, and
edge-excluded propagation can each take substantial time.

The scripts resolve the recorded dataset/attack/budget defaults from
`attack/utils.py`. Do not add global training overrides to the grid scripts:
some paper settings use validation-selected per-setting parameters. Every run
writes its resolved parameters and five trial accuracies to an ignored
`logs/` directory.

## Mapping from paper to code

| Paper component | Implementation |
| --- | --- |
| Edge-excluded heterogeneous edge-risk estimation | `module1/hetero_ppr_refine.py` |
| Edge-risk-guided graph purification | `module1/hetero_ppr_refine.py` |
| Residual edge-risk-aware node-risk estimation | `module2/refine.py` |
| Node-risk-aware supervised loss | `train.py` |
| DICE, Random, Metattack, PGD, adaptive PGD | `attack/generate.py`, `attack/methods.py` |
| NIPA node injection | `attack/injection/` |

## Evaluation protocol

- Main datasets: Cora, CiteSeer, and ACM.
- Main attacks: DICE, Random, Metattack, and PGD.
- Perturbation rates: 10%, 15%, and 20%.
- Large-graph evaluation: PubMed under DICE and Random at 5%–20%.
- Node-injection evaluation: NIPA on Cora and CiteSeer at 1% and 2%.
- Adaptive evaluation: defense-aware adaptive PGD.
- Metric: node-classification accuracy, reported over five independent
  defense-training runs on the same fixed attacked graph.
- The default classifier is a two-layer GCN with hidden dimension 32, dropout
  0.5, learning rate 0.01, and weight decay \(5\times10^{-4}\).
- A small number of dataset/attack/budget settings use the recorded
  validation-selected overrides in `attack/utils.py`; the run log records the
  values actually applied.
- The NIPA adapter retains its separately documented official 16-hidden-unit
  victim-model setting.

The main protocol is also recorded in `configs/paper_protocol.json`.

With the pinned environment, the five-run averages should be close to the
values reported in the paper. Exact last-decimal agreement is not guaranteed
across CUDA, PyTorch, sparse-kernel, and hardware versions.

## Third-party attack code

Defense-baseline implementations and evaluation entry points are intentionally
excluded from this reviewer release. DICE, Random, Metattack, and PGD use the
installed DeepRobust package. Only NIPA needs a pinned source subset for
compatibility with the paper protocol; its provenance and MIT license are
retained under `third_party/`. See `ATTACKS.md` for the complete attack mapping.


## Anonymous-review notes

- The repository contains no author names, affiliations, personal email
  addresses, server paths, commit history, or experiment logs from this work.
- This archive is intended for direct conference upload and contains no
  external repository address; the manuscript does not need a code link.
- Third-party author names and contact details remain only where required by
  upstream licenses and source attribution.
- The repository does not include result-summary tables, as requested for this
  reviewer release.
