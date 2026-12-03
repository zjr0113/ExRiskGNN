# Benchmark Datasets

This directory bundles the four public benchmark datasets used in the ExRiskGNN
paper in the exact formats consumed by `deeprobust==0.2.11`, enabling offline,
reproducible runs without external downloads.

- **Bundled dataset directory**: https://github.com/zjr0113/ExRiskGNN/tree/main/data

## Dataset mapping and upstream sources

| Dataset | Bundled files | Upstream source |
| --- | --- | --- |
| **Cora** | `cora.npz` | DeepRobust / Nettack & Metattack ([gnn-meta-attack](https://github.com/danielzuegner/gnn-meta-attack/tree/master/data), [DeepRobust](https://github.com/DSE-MSU/DeepRobust)) |
| **CiteSeer** | `citeseer.npz` | DeepRobust / Nettack & Metattack ([gnn-meta-attack](https://github.com/danielzuegner/gnn-meta-attack/tree/master/data), [DeepRobust](https://github.com/DSE-MSU/DeepRobust)) |
| **ACM** | `acm.zip` and extracted `acm/` | Pro-GNN / DeepRobust ([Pro-GNN `other_datasets`](https://github.com/ChandlerBang/Pro-GNN/tree/master/other_datasets)) |
| **PubMed** | `ind.pubmed.*` | Planetoid / Kipf GCN ([tkipf/gcn](https://github.com/tkipf/gcn/tree/master/gcn/data)) |

## Preprocessing and split protocol

- `data_load.py` loads all four datasets through DeepRobust's `nettack` setting,
  retaining the **largest connected component (LCC)** and creating a fixed,
  stratified **10% / 10% / 80%** train/validation/test split with `split_seed=15`.
- Both `acm.zip` and the extracted `acm/` directory are kept because
  `deeprobust==0.2.11` checks for `acm.zip` before deciding whether to download
  and then reads the extracted files under `acm/`.
- Generated attacked graphs (`attacks/`), intermediate purification/node-risk
  tensors (`gw2/`), and training logs (`logs/`) are excluded from version
  control and built automatically from these clean inputs by the reproduction
  scripts.
