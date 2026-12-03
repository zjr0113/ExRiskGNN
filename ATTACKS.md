# Attack generation

The paper uses five structure-only poisoning attacks and one node-injection
attack. Attack generation is separated from the five defense-training trials:
each dataset/attack/budget setting first produces one fixed attacked graph, and
all five ExRiskGNN trials reuse that graph.

## Structure-only attacks

`attack/generate.py` retains the attacks evaluated in the paper:

| Name | Implementation | Paper scope |
| --- | --- | --- |
| DICE | DeepRobust `DICE` | Cora, CiteSeer, ACM, PubMed |
| Random | DeepRobust `Random` with edge flips | Cora, CiteSeer, ACM, PubMed |
| Metattack | DeepRobust structure-only Meta-Self | Cora, CiteSeer, ACM |
| PGD | DeepRobust `PGDAttack` | Cora, CiteSeer, ACM |
| Adaptive PGD | Fixed defense-aware differentiable surrogate | Cora, CiteSeer |

Example:

```bash
python -m attack.generate \
  --dataset cora \
  --attack mettack \
  --ptb_rate 0.10 \
  --attack_seed 15 \
  --split_seed 15
```

The perturbation budget is
`floor(ptb_rate * number_of_clean_undirected_edges)`. Generated adjacency
tensors and metadata are stored below
`attacks/deeprobust_nettack_s15/<dataset>/`. These generated files are ignored
by Git.

The standard paper scripts use attack seed 15 and split seed 15. Metattack uses
the Meta-Self variant with a structure-only objective. Standard PGD uses 18
optimization epochs and stores the exact surrogate and optimization settings in
its generated metadata. The adaptive attack uses the fixed,
dataset-independent surrogate defined in `attack/utils.py`. It starts from the
corresponding standard-PGD graph, performs 30 projected-gradient steps with
three surrogate-victim updates per step, and selects the iterate with the best
combined defense-aware and raw-GCN objective. Generate the standard-PGD graph for the same dataset, perturbation rate, and
seed before calling `python -m attack.generate --attack adaptive_pgd` manually.
`scripts/run_adaptive_grid.sh` checks for the corresponding standard-PGD graph
and generates it automatically if it is missing.

## NIPA node injection

`attack/injection/nipa_test.py` is a compatibility adapter around the pinned,
minimal DeepRobust NIPA source in `third_party/nipa_deeprobust_original`.
It writes the attacked adjacency, features, labels, train/validation/test masks,
injected-edge record, and metadata required by ExRiskGNN.

The paper evaluates Cora and CiteSeer at injection ratios 1% and 2%:

```bash
bash scripts/run_nipa_setting.sh cora 0.01
bash scripts/run_nipa_setting.sh cora 0.02
bash scripts/run_nipa_setting.sh citeseer 0.01
bash scripts/run_nipa_setting.sh citeseer 0.02
```

NIPA attack seed 1 is distinct from the five victim-training seeds. Its victim
GCN follows the official 16-hidden-unit setting. The exact per-setting attack
and defense parameters are recorded in `configs/nipa_protocol.json`.

The upstream NIPA implementation states that it was still under testing. The
vendored algorithm files therefore remain unchanged. Compatibility fixes for
modern NumPy, SciPy, NetworkX, and PyTorch, plus the appended-node label-index
correction, are isolated in the project adapter.
