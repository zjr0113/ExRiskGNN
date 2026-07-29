# Bundled benchmark data

This directory contains the four public benchmark datasets used in the paper,
stored in the formats consumed by the pinned DeepRobust data loader.

| Dataset | Bundled files |
| --- | --- |
| Cora | `cora.npz` |
| CiteSeer | `citeseer.npz` |
| ACM | `acm.zip` and the extracted `acm/` directory |
| PubMed | `ind.pubmed.*` |

The loader applies the largest-connected-component preprocessing and the fixed
stratified split described in the main README. Generated attacked graphs and
intermediate defense artifacts are not bundled; the reproduction scripts build
them from these clean inputs.
