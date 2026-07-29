# Vendored node-injection source

## NIPA (DeepRobust)

- Repository: https://github.com/DSE-MSU/DeepRobust
- Commit: `92ad433645fef68c8e3d74458451842323809bf6`
- DeepRobust version at this commit: `0.2.11`
- License: MIT
- Local path: `third_party/nipa_deeprobust_original`
- Original implementation: `deeprobust/graph/global_attack/nipa.py`
- Original environment/configuration: `deeprobust/graph/rl/nipa_env.py` and
  `deeprobust/graph/rl/nipa_config.py`
- Original example: `examples/graph/test_nipa.py`

Only the upstream files required to run NIPA are retained. Unused attacks,
defense baselines, examples, and packaging files are excluded. The retained
NIPA algorithm files are unchanged; package `__init__.py` files are narrowed
to the retained modules. Project-specific compatibility code lives under
`attack/injection`, and the upstream MIT license remains included.
