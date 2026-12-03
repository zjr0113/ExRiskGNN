

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDORED_ROOT = PROJECT_ROOT / "third_party" / "nipa_deeprobust_original"
VENDORED_COMMIT = "92ad433645fef68c8e3d74458451842323809bf6"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def install_runtime_compatibility() -> None:

    from scipy.sparse.linalg import eigsh

    arpack_name = "scipy.sparse.linalg.eigen.arpack"
    if arpack_name not in sys.modules:
        arpack_module = types.ModuleType(arpack_name)
        arpack_module.eigsh = eigsh
        sys.modules[arpack_name] = arpack_module
    if not hasattr(nx, "from_scipy_sparse_matrix"):
        nx.from_scipy_sparse_matrix = nx.from_scipy_sparse_array
    if not hasattr(np, "int"):
        np.int = int

def import_official_components():
    sys.path.insert(0, str(VENDORED_ROOT))
    install_runtime_compatibility()

    from deeprobust.graph.data import Dataset
    from deeprobust.graph.defense import GCN
    from deeprobust.graph.global_attack.nipa import NIPA
    from deeprobust.graph.rl.nipa_env import GraphNormTool, NodeInjectionEnv, StaticGraph
    from deeprobust.graph.utils import accuracy, loss_acc, normalize_feature, preprocess

    return (
        Dataset,
        GCN,
        NIPA,
        GraphNormTool,
        NodeInjectionEnv,
        StaticGraph,
        accuracy,
        loss_acc,
        normalize_feature,
        preprocess,
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official-source-backed NIPA compatibility test")
    parser.add_argument("--dataset", default="cora", choices=["cora", "citeseer", "pubmed"])
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--edge-budget", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=15)
    parser.add_argument("--attack-seed", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--burn-in", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--attack-lr", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-step", type=int, default=30000)
    parser.add_argument("--reward-type", default="binary", choices=["binary", "nll"])
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--mlp-hidden", type=int, default=64)
    parser.add_argument("--max-lv", type=int, default=1)
    parser.add_argument("--gm", default="mean_field", choices=["mean_field", "gcn"])
    parser.add_argument("--victim-hidden", type=int, default=16)
    parser.add_argument("--victim-epochs", type=int, default=200)
    parser.add_argument("--victim-patience", type=int, default=30)
    parser.add_argument("--victim-dropout", type=float, default=0.5)
    parser.add_argument("--victim-weight-decay", type=float, default=5e-4)
    parser.add_argument("--feature-noise-std", type=float, default=1.0)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--checkpoint-path",
        default="",
        help="Optional trained NIPA checkpoint; skips RL training and reconstructs the greedy attack graph.",
    )
    parser.add_argument("--save-attack-graph", action="store_true")
    parser.add_argument("--artifact-root", default="attacks/injection")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="logs/nipa_test")
    return parser.parse_args()

def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.ratio < 1:
        raise ValueError("ratio must be between 0 and 1")
    if args.episodes <= 0 or args.batch_size <= 0:
        raise ValueError("episodes and batch-size must be positive")
    if args.burn_in < args.batch_size:
        raise ValueError("burn-in must be at least batch-size for the official replay memory")
    if args.edge_budget is not None and args.edge_budget <= 0:
        raise ValueError("edge-budget must be positive")

def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def enlarge_graph(adj: sp.spmatrix, n_injected: int) -> sp.csr_matrix:
    n = adj.shape[0]
    top = sp.hstack((adj, sp.csr_matrix((n, n_injected))), format="csr")
    bottom = sp.csr_matrix((n_injected, n + n_injected))
    return sp.vstack((top, bottom), format="csr").astype(np.float32)

def main() -> None:
    args = parse_args()
    validate_args(args)
    seed_all(args.attack_seed)
    device = choose_device(args.device)
    started = time.time()

    (
        Dataset,
        GCN,
        NIPA,
        GraphNormTool,
        NodeInjectionEnv,
        StaticGraph,
        accuracy,
        loss_acc,
        normalize_feature,
        preprocess,
    ) = import_official_components()

    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data = Dataset(
        root=str(data_dir),
        name=args.dataset,
        setting="nettack",
        seed=args.split_seed,
    )
    clean_adj = data.adj.tocsr().astype(np.float32)
    clean_features = data.features.tocsr().astype(np.float32)
    clean_labels = np.asarray(data.labels, dtype=np.int64)
    idx_train = np.asarray(data.idx_train, dtype=np.int64)
    idx_val = np.asarray(data.idx_val, dtype=np.int64)
    idx_test = np.asarray(data.idx_test, dtype=np.int64)

    n_original, feature_dim = clean_features.shape
    n_injected = int(args.ratio * n_original)
    if n_injected <= 0:
        raise ValueError("ratio produced zero injected nodes")
    average_degree = float(clean_adj.sum() / n_original)
    edge_budget = args.edge_budget or int(n_injected * average_degree)
    n_classes = int(clean_labels.max()) + 1
    injected_nodes = np.arange(n_original, n_original + n_injected, dtype=np.int64)

    rng = np.random.RandomState(args.attack_seed)
    mean_feature = np.asarray(clean_features.mean(axis=0), dtype=np.float32)
    injected_features = mean_feature + rng.normal(
        0.0, args.feature_noise_std, size=(n_injected, feature_dim)
    ).astype(np.float32)
    full_features = sp.vstack((clean_features, sp.csr_matrix(injected_features)), format="csr")
    full_features = normalize_feature(full_features)
    injected_labels = rng.choice(n_classes, n_injected).astype(np.int64)
    full_labels = np.hstack((clean_labels, injected_labels))
    full_adj = enlarge_graph(clean_adj, n_injected)

    StaticGraph.graph = nx.from_scipy_sparse_array(full_adj)
    action_space = nx.to_dict_of_lists(StaticGraph.graph)

    adj_t, features_t, labels_full_t = preprocess(
        full_adj,
        full_features,
        full_labels,
        preprocess_adj=False,
        sparse=True,
        device=device,
    )
    labels_clean_t = torch.as_tensor(clean_labels, dtype=torch.long, device=device)
    labels_injected_t = torch.as_tensor(injected_labels, dtype=torch.long, device=device)

    victim = GCN(
        nfeat=feature_dim,
        nclass=n_classes,
        nhid=args.victim_hidden,
        dropout=args.victim_dropout,
        weight_decay=args.victim_weight_decay,
        device=device,
    ).to(device)
    victim.fit(
        features_t,
        adj_t,
        labels_full_t,
        idx_train,
        idx_val,
        train_iters=args.victim_epochs,
        patience=args.victim_patience,
    )
    victim.norm_tool = GraphNormTool(normalize=True, gm="gcn", device=device)
    victim.eval()
    with torch.no_grad():
        clean_output = victim(features_t, victim.adj_norm)
        clean_test_acc = float(accuracy(clean_output[idx_test], labels_clean_t[idx_test]).item())
        clean_val_acc = float(accuracy(clean_output[idx_val], labels_clean_t[idx_val]).item())

    env = NodeInjectionEnv(
        features_t,
        labels_full_t,
        idx_train,
        idx_val,
        action_space,
        victim,
        ratio=args.ratio,
        reward_type=args.reward_type,
    )

    env.ori_adj_size = n_original
    env.all_nodes = np.arange(n_original + n_injected, dtype=np.int64)
    env.injected_nodes = injected_nodes.copy()
    env.idx_train = np.hstack((idx_train, injected_nodes))
    env.labels = labels_clean_t
    env.modified_label_list = [labels_injected_t.clone() for _ in range(env.parallel_size)]
    env.n_perturbations = edge_budget

    def compatible_env_step(self, actions, inference=False):

        if self.first_nodes is None:
            assert (self.n_steps + 1) % 3 == 1
            self.first_nodes = actions[:]
        if (self.n_steps + 1) % 3 == 2:
            self.second_nodes = actions[:]
            for i in range(self.parallel_size):
                self.modified_list[i].add_edge(self.first_nodes[i], actions[i], 1.0)
        if (self.n_steps + 1) % 3 == 0:
            for i in range(self.parallel_size):
                self.modified_label_list[i][self.first_nodes[i] - self.ori_adj_size] = actions[i]
            self.first_nodes = None
            self.second_nodes = None

        self.n_steps += 1
        self.overall_steps += 1
        if not inference and self.isActionFinished():
            rewards = []
            for i in range(self.parallel_size):
                extra_adj = self.modified_list[i].get_extra_adj(device=self.labels.device)
                adj = self.classifier.norm_tool.norm_extra(extra_adj)
                current_labels = torch.cat((self.labels, self.modified_label_list[i]))
                self.classifier.fit(
                    self.features,
                    adj,
                    current_labels,
                    self.idx_train,
                    self.idx_val,
                    normalize=False,
                    patience=30,
                )
                output = self.classifier(self.features, adj)
                _, correct = loss_acc(output, current_labels, self.idx_val, avg_loss=False)
                acc = correct.sum()
                reward = 1 if self.previous_acc[i] - acc > 0 else -1
                self.previous_acc[i] = acc
                rewards.append(reward)
            self.rewards = np.asarray(rewards, dtype=np.float32)

    env.step = types.MethodType(compatible_env_step, env)

    run_dir = (
        Path(args.output_dir)
        / args.dataset
        / f"ratio_{args.ratio:g}_seed_{args.attack_seed}_ep_{args.episodes}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    agent = NIPA(
        env,
        features_t,
        labels_clean_t,
        env.idx_train,
        idx_val,
        idx_test,
        action_space,
        num_wrong=0,
        ratio=args.ratio,
        reward_type=args.reward_type,
        batch_size=args.batch_size,
        save_dir=str(run_dir / "checkpoint"),
        bilin_q=1,
        embed_dim=args.latent_dim,
        mlp_hidden=args.mlp_hidden,
        max_lv=args.max_lv,
        gm=args.gm,
        device=device,
    )
    agent.injected_nodes = injected_nodes.copy()
    agent.burn_in = args.burn_in
    agent.GAMMA = args.gamma
    agent.eps_start = args.eps_start
    agent.eps_end = args.eps_end
    agent.eps_step = args.eps_step

    def compatible_agent_eval(self, training=True):

        from itertools import count

        self.env.init_overall_steps()
        self.env.setup()
        for _ in count():
            self.env.setup()
            time_t = 0
            while not self.env.isActionFinished():
                actions = self.make_actions(time_t, greedy=True)
                self.env.step(actions, inference=True)
                time_t += 1
            if self.env.isTerminal():
                break

        extra_adj = self.env.modified_list[0].get_extra_adj(device=self.labels.device)
        adj = self.env.classifier.norm_tool.norm_extra(extra_adj)
        current_labels = torch.cat((self.labels, self.env.modified_label_list[0]))
        self.env.classifier.fit(
            self.features,
            adj,
            current_labels,
            self.idx_train,
            self.idx_val,
            normalize=False,
            patience=50,
        )
        output = self.env.classifier(self.features, adj)
        _, val_acc = loss_acc(output, current_labels, self.idx_val)
        print(f"[nipa-greedy-eval] val_acc={float(val_acc):.6f}", flush=True)

        is_better = self.best_eval is None or val_acc < self.best_eval
        if training and is_better:
            torch.save(self.net.state_dict(), Path(self.save_dir) / "epoch-best.model")
            (Path(self.save_dir) / "epoch-best-val.txt").write_text(
                f"{float(val_acc):.6f}\n", encoding="utf-8"
            )
            self.best_eval = val_acc

    agent.eval = types.MethodType(compatible_agent_eval, agent)

    plan = {
        "dataset": args.dataset,
        "device": str(device),
        "official_source_commit": VENDORED_COMMIT,
        "split_seed": args.split_seed,
        "attack_seed": args.attack_seed,
        "ratio": args.ratio,
        "n_original_nodes": n_original,
        "n_injected_labeled_nodes": n_injected,
        "edge_budget": edge_budget,
        "average_degree": average_degree,
        "episodes": args.episodes,
        "burn_in": args.burn_in,
        "batch_size": args.batch_size,
        "attack_lr": args.attack_lr,
        "gamma": args.gamma,
        "td_loss": "smooth_l1_beta_1.0",
        "epsilon": [args.eps_start, args.eps_end, args.eps_step],
        "reward_type": args.reward_type,
        "clean_val_accuracy": clean_val_acc,
        "clean_test_accuracy": clean_test_acc,
        "saves_attacked_graph": bool(args.save_attack_graph),
    }
    print("[nipa-test-plan]", flush=True)
    print(json.dumps(plan, indent=2), flush=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    best_checkpoint = (
        Path(args.checkpoint_path)
        if args.checkpoint_path
        else Path(agent.save_dir) / "epoch-best.model"
    )
    if args.checkpoint_path:
        if not best_checkpoint.is_file():
            raise FileNotFoundError(f"NIPA checkpoint not found: {best_checkpoint}")
        agent.net.load_state_dict(torch.load(best_checkpoint, map_location=device))
        agent.eval(training=False)
    else:
        agent.train(num_episodes=args.episodes, lr=args.attack_lr)
        if best_checkpoint.exists():
            agent.net.load_state_dict(torch.load(best_checkpoint, map_location=device))
            agent.eval(training=False)

    final_edges = list(env.modified_list[0].directed_edges)
    extra_adj = env.modified_list[0].get_extra_adj(device=device)
    attacked_adj_norm = victim.norm_tool.norm_extra(extra_adj)
    with torch.no_grad():
        attacked_output = victim(features_t, attacked_adj_norm)
        attacked_test_acc = float(accuracy(attacked_output[idx_test], labels_clean_t[idx_test]).item())
        attacked_val_acc = float(accuracy(attacked_output[idx_val], labels_clean_t[idx_val]).item())

    optimized_labels = env.modified_label_list[0].detach().cpu().numpy()
    attacked_adj = full_adj.tolil(copy=True)
    for u, v in final_edges:
        attacked_adj[int(u), int(v)] = 1.0
        attacked_adj[int(v), int(u)] = 1.0
    attacked_adj = attacked_adj.tocsr()
    attacked_labels = np.hstack((clean_labels, optimized_labels))
    clean_features_normalized = normalize_feature(clean_features.copy())

    def paired_accuracy(adj, features, labels, train_index, eval_seed):
        seed_all(eval_seed)
        adj_eval, features_eval, labels_eval = preprocess(
            adj,
            features,
            labels,
            preprocess_adj=False,
            sparse=True,
            device=device,
        )
        model = GCN(
            nfeat=feature_dim,
            nclass=n_classes,
            nhid=args.victim_hidden,
            dropout=args.victim_dropout,
            weight_decay=args.victim_weight_decay,
            device=device,
        ).to(device)
        model.fit(
            features_eval,
            adj_eval,
            labels_eval,
            train_index,
            idx_val,
            train_iters=args.victim_epochs,
            patience=args.victim_patience,
        )
        model.eval()
        with torch.no_grad():
            output = model(features_eval, model.adj_norm)
            return float(accuracy(output[idx_test], labels_eval[idx_test]).item())

    paired_results = []
    for eval_seed in args.eval_seeds:
        clean_acc = paired_accuracy(
            clean_adj,
            clean_features_normalized,
            clean_labels,
            idx_train,
            eval_seed,
        )
        attack_acc = paired_accuracy(
            attacked_adj,
            full_features,
            attacked_labels,
            env.idx_train,
            eval_seed,
        )
        paired_results.append(
            {
                "seed": int(eval_seed),
                "clean_test_accuracy": clean_acc,
                "attacked_test_accuracy": attack_acc,
                "change": attack_acc - clean_acc,
            }
        )
        print(
            f"[paired-eval] seed={eval_seed} clean={clean_acc:.6f} "
            f"attacked={attack_acc:.6f} change={attack_acc - clean_acc:+.6f}",
            flush=True,
        )

    paired_clean = np.asarray([row["clean_test_accuracy"] for row in paired_results])
    paired_attacked = np.asarray([row["attacked_test_accuracy"] for row in paired_results])
    paired_change = paired_attacked - paired_clean
    all_edges_touch_injected = all(
        int(u) >= n_original or int(v) >= n_original for u, v in final_edges
    )
    artifact_paths = None
    if args.save_attack_graph:
        from attack.utils import normalize_binary_scipy_adj, scipy_adj_to_torch_sparse

        artifact_dir = (
            Path(args.artifact_root)
            / args.dataset
            / "nipa"
            / f"ratio_{args.ratio:g}_seed_{args.attack_seed}"
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"nipa_ratio{args.ratio:g}_ninj{n_injected}_nedge{edge_budget}_s{args.attack_seed}"
        raw_adj_path = artifact_dir / f"{prefix}_adj_raw.pt"
        norm_adj_path = artifact_dir / f"{prefix}_adj.pt"
        feature_path = artifact_dir / f"{prefix}_feat.pt"
        label_path = artifact_dir / f"{prefix}_labels.pt"
        train_mask_path = artifact_dir / f"{prefix}_train_mask.pt"
        val_mask_path = artifact_dir / f"{prefix}_val_mask.pt"
        test_mask_path = artifact_dir / f"{prefix}_test_mask.pt"
        edge_path = artifact_dir / f"{prefix}_injected_edges.pt"
        meta_path = artifact_dir / f"{prefix}_meta.json"

        raw_adj_tensor = scipy_adj_to_torch_sparse(attacked_adj)
        norm_adj_tensor = scipy_adj_to_torch_sparse(normalize_binary_scipy_adj(attacked_adj))
        full_feature_tensor = torch.as_tensor(full_features.toarray(), dtype=torch.float32)
        full_label_tensor = torch.as_tensor(attacked_labels, dtype=torch.long)
        train_mask = torch.zeros(n_original + n_injected, dtype=torch.bool)
        val_mask = torch.zeros_like(train_mask)
        test_mask = torch.zeros_like(train_mask)
        train_mask[torch.as_tensor(env.idx_train, dtype=torch.long)] = True
        val_mask[torch.as_tensor(idx_val, dtype=torch.long)] = True
        test_mask[torch.as_tensor(idx_test, dtype=torch.long)] = True
        injected_edge_tensor = torch.as_tensor(final_edges, dtype=torch.long)

        torch.save(raw_adj_tensor, raw_adj_path)
        torch.save(norm_adj_tensor, norm_adj_path)
        torch.save(full_feature_tensor, feature_path)
        torch.save(full_label_tensor, label_path)
        torch.save(train_mask, train_mask_path)
        torch.save(val_mask, val_mask_path)
        torch.save(test_mask, test_mask_path)
        torch.save(injected_edge_tensor, edge_path)
        artifact_meta = {
            "dataset": args.dataset,
            "attack": "nipa",
            "attack_family": "global_node_injection_poisoning",
            "official_source_commit": VENDORED_COMMIT,
            "ratio": args.ratio,
            "n_original_nodes": n_original,
            "n_injected_nodes": n_injected,
            "n_injection_edges": len(final_edges),
            "injected_node_ids": injected_nodes.tolist(),
            "injected_nodes_are_labeled": True,
            "injected_nodes_in_train_mask": True,
            "split_seed": args.split_seed,
            "attack_seed": args.attack_seed,
            "episodes": args.episodes,
            "burn_in": args.burn_in,
            "batch_size": args.batch_size,
            "attack_lr": args.attack_lr,
            "gamma": args.gamma,
            "eps_start": args.eps_start,
            "eps_end": args.eps_end,
            "eps_step": args.eps_step,
            "reward_type": args.reward_type,
            "feature_initialization": "clean_mean_plus_gaussian_then_row_normalize",
            "feature_noise_std": args.feature_noise_std,
            "all_added_edges_touch_injected_nodes": all_edges_touch_injected,
            "optimized_label_changes": int(np.sum(optimized_labels != injected_labels)),
            "paired_retraining_mean_change": float(paired_change.mean()),
            "compatibility_adapter": [
                "modern_scipy_networkx_api_aliases",
                "appended_node_id_mapping",
                "optimized_injected_label_alignment",
                "complete_label_vector_for_reward_and_evaluation",
            ],
        }
        meta_path.write_text(json.dumps(artifact_meta, indent=2), encoding="utf-8")
        artifact_paths = {
            "directory": str(artifact_dir),
            "raw_adjacency": str(raw_adj_path),
            "normalized_adjacency": str(norm_adj_path),
            "features": str(feature_path),
            "labels": str(label_path),
            "train_mask": str(train_mask_path),
            "validation_mask": str(val_mask_path),
            "test_mask": str(test_mask_path),
            "injected_edges": str(edge_path),
            "metadata": str(meta_path),
        }
    best_eval = None if agent.best_eval is None else float(torch.as_tensor(agent.best_eval).item())
    summary = {
        **plan,
        "attacked_val_accuracy": attacked_val_acc,
        "attacked_test_accuracy": attacked_test_acc,
        "test_accuracy_change": attacked_test_acc - clean_test_acc,
        "checkpoint_selection_metric": "validation_accuracy",
        "best_attacked_validation_accuracy_during_training": best_eval,
        "actual_injected_edges": len(final_edges),
        "all_added_edges_touch_injected_nodes": all_edges_touch_injected,
        "optimized_label_changes": int(np.sum(optimized_labels != injected_labels)),
        "paired_retraining": {
            "seeds": [int(seed) for seed in args.eval_seeds],
            "runs": paired_results,
            "clean_mean": float(paired_clean.mean()),
            "clean_std": float(paired_clean.std(ddof=0)),
            "attacked_mean": float(paired_attacked.mean()),
            "attacked_std": float(paired_attacked.std(ddof=0)),
            "mean_change": float(paired_change.mean()),
            "change_std": float(paired_change.std(ddof=0)),
        },
        "attack_artifacts": artifact_paths,
        "elapsed_seconds": time.time() - started,
        "status": "completed",
        "attacked_graph_saved": bool(args.save_attack_graph),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[nipa-test-summary]", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
