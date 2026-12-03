# Vendored node-injection source

## NIPA (DeepRobust)

- Upstream project: [DeepRobust (DSE-MSU)](https://github.com/DSE-MSU/DeepRobust)
- Commit: `92ad433645fef68c8e3d74458451842323809bf6`
- DeepRobust version at this commit: `0.2.11`
- License: MIT (`third_party/nipa_deeprobust_original/LICENSE`)
- Local path: `third_party/nipa_deeprobust_original`
- Retained upstream modules:
  - `deeprobust/graph/data/dataset.py` (dataset loader used by the NIPA adapter)
  - `deeprobust/graph/defense/gcn.py`
  - `deeprobust/graph/global_attack/nipa.py`
  - `deeprobust/graph/rl/{env.py, nipa_config.py, nipa_env.py, nipa_q_net_node.py, nstep_replay_mem.py}`
  - `deeprobust/graph/utils.py`
- Original upstream example reference: `examples/graph/test_nipa.py`

Only the upstream files required to run NIPA are retained. Unused attacks,
defense baselines, examples, and packaging files are excluded. The retained
NIPA algorithm and loader files are unchanged; package `__init__.py` files are
narrowed to the retained modules. Project-specific compatibility code lives
under `attack/injection/`, and the upstream MIT license remains included.
