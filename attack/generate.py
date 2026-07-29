import argparse
import json
import os

import numpy as np
import torch

from data_load import load_data
from .methods import (
    run_adaptive_pgd,
    run_dice,
    run_mettack,
    run_pgd,
    run_random_attack,
)
from .utils import (
    attack_adj_path,
    attack_feat_path,
    edge_index_to_scipy_adj,
    normalize_binary_scipy_adj,
    scipy_adj_to_torch_sparse,
    torch_adj_to_scipy,
    data_setting_tag,
    graybox_fixed_proxy_config,
)

def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def parse_args():
    parser = argparse.ArgumentParser(description="Generate attacked adjacency/features with retained DeepRobust attacks.")
    parser.add_argument("--dataset", type=str, default="citeseer", choices=["cora", "citeseer", "pubmed", "acm"])
    parser.add_argument("--attack", type=str, required=True, choices=["adaptive_pgd", "dice", "mettack", "pgd", "random"])
    parser.add_argument("--ptb_rate", type=float, required=True, help="Perturbation rate, e.g. 0.1 for 10%%.")
    parser.add_argument("--attack_seed", type=int, default=15)
    parser.add_argument("--attack_dir", type=str, default="attacks")
    parser.add_argument("--data_source", type=str, default="deeprobust", choices=["deeprobust"])
    parser.add_argument("--deeprobust_setting", type=str, default="nettack", choices=["nettack"],
                        help="DeepRobust adversarial split setting, not the Nettack attack method.")
    parser.add_argument("--split_seed", type=int, default=15)

    parser.add_argument("--mettack_model", type=str, default="Meta-Self",
                        choices=["Meta-Self", "A-Meta-Self", "Meta-Train", "A-Meta-Train"])
    parser.add_argument("--mettack_epochs", type=int, default=400)
    parser.add_argument("--mettack_hidden", type=int, default=16)
    parser.add_argument("--mettack_dropout", type=float, default=0.5)
    parser.add_argument("--mettack_lr", type=float, default=0.01)
    parser.add_argument("--mettack_weight_decay", type=float, default=5e-4)
    parser.add_argument("--mettack_patience", type=int, default=30)
    parser.add_argument("--mettack_device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device used by structure-only Metattack.")

    parser.add_argument("--pgd_epochs", type=int, default=18,
                        help="Optimization epochs used by DeepRobust PGDAttack.")
    parser.add_argument("--pgd_hidden", type=int, default=16)
    parser.add_argument("--pgd_dropout", type=float, default=0.5)
    parser.add_argument("--pgd_lr", type=float, default=0.01)
    parser.add_argument("--pgd_weight_decay", type=float, default=5e-4)
    parser.add_argument("--pgd_loss_type", type=str, default="CE", choices=["CE", "CW"])
    parser.add_argument("--pgd_device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Device used by DeepRobust PGDAttack.")

    parser.add_argument("--adaptive_pgd_step_size", type=float, default=0.05,
                        help="Normalized gradient step size for the fixed gray-box attack.")
    parser.add_argument("--adaptive_pgd_edge_temperature", type=float, default=0.08,
                        help="Temperature of the soft reliability-guided purification proxy.")
    parser.add_argument("--adaptive_pgd_epochs", type=int, default=30,
                        help="Number of projected-gradient steps.")
    parser.add_argument("--adaptive_pgd_inner_steps", type=int, default=3,
                        help="Surrogate victim updates per projected-gradient step.")
    parser.add_argument("--adaptive_pgd_loss_type", type=str, default="CE", choices=["CE", "CW"],
                        help="Classification objective optimized through the fixed gray-box surrogate.")
    parser.add_argument("--adaptive_pgd_initialization", type=str, default="pgd",
                        choices=["zero", "random", "pgd"],
                        help="Initialize from zero, a random feasible point, or a fixed standard-PGD graph.")
    parser.add_argument("--adaptive_pgd_init_path", type=str, default=None,
                        help="Path to the fixed standard-PGD adjacency when initialization=pgd.")
    parser.add_argument("--adaptive_pgd_selection", type=str, default="best", choices=["best", "final"],
                        help="Save the best surrogate-objective iterate or the final iterate.")
    parser.add_argument("--adaptive_pgd_raw_objective_weight", type=float, default=2.0,
                        help="Weight of an auxiliary raw-GCN surrogate attack objective.")

    parser.add_argument("--random_attack_type", type=str, default="flip", choices=["add", "remove", "flip"])

    return parser.parse_args()

def main():
    args = parse_args()
    setup_seed(args.attack_seed)

    normalize_for_attack = 0
    data, _ = load_data(
        dset=args.dataset,
        normalize_features=normalize_for_attack,
        data_source=args.data_source,
        deeprobust_setting=args.deeprobust_setting,
        split_seed=args.split_seed,
    )
    adj = edge_index_to_scipy_adj(data.edge_index, data.num_nodes)
    labels = data.y.detach().cpu().numpy()
    features = data.x.detach().cpu().numpy()
    n_edges = int(adj.nnz // 2)
    n_perturbations = int(args.ptb_rate * n_edges)
    print(f">>> dataset: {args.dataset}")
    print(f">>> attack: {args.attack}")
    print(f">>> ptb_rate: {args.ptb_rate}")
    print(f">>> clean undirected edges: {n_edges}")
    print(f">>> n_perturbations: {n_perturbations}")

    modified_features = None
    attack_info = {}
    if args.attack == "dice":
        modified_adj = run_dice(adj, labels, n_perturbations, seed=args.attack_seed)
    elif args.attack == "pgd":
        idx_train = torch.where(data.train_mask)[0].detach().cpu().numpy()
        idx_val = torch.where(data.val_mask)[0].detach().cpu().numpy()
        idx_test = torch.where(data.test_mask)[0].detach().cpu().numpy()
        modified_adj, modified_features = run_pgd(
            adj, features, labels,
            idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
            n_perturbations=n_perturbations,
            seed=args.attack_seed, epochs=args.pgd_epochs, hidden=args.pgd_hidden,
            dropout=args.pgd_dropout, lr=args.pgd_lr, weight_decay=args.pgd_weight_decay,
            loss_type=args.pgd_loss_type, device=args.pgd_device,
        )
        attack_info = {
            "pgd_epochs": int(args.pgd_epochs),
            "pgd_hidden": int(args.pgd_hidden),
            "pgd_dropout": float(args.pgd_dropout),
            "pgd_lr": float(args.pgd_lr),
            "pgd_weight_decay": float(args.pgd_weight_decay),
            "pgd_loss_type": str(args.pgd_loss_type),
            "pgd_device": str(args.pgd_device),
            "pgd_protocol": "node_aligned_pseudo_labels_train_plus_test",
            "pgd_normalize_features": True,
            "pgd_use_pseudo_labels": True,
            "pgd_uses_idx_val_for_target_gcn": True,
            "attack_structure": True,
            "attack_features": False,
        }
    elif args.attack == "adaptive_pgd":
        idx_train = torch.where(data.train_mask)[0].detach().cpu().numpy()
        idx_val = torch.where(data.val_mask)[0].detach().cpu().numpy()
        idx_test = torch.where(data.test_mask)[0].detach().cpu().numpy()
        proxy_config = graybox_fixed_proxy_config()
        init_adj = None
        initialization_mode = args.adaptive_pgd_initialization
        initialization_path = None
        if initialization_mode == "pgd":
            initialization_path = args.adaptive_pgd_init_path
            if not initialization_path:
                initialization_path = attack_adj_path(
                    dataset=args.dataset,
                    attack="pgd",
                    ptb_rate=args.ptb_rate,
                    attack_seed=args.attack_seed,
                    attack_dir="attacks",
                    data_tag=data_setting_tag(args),
                )
            if not os.path.exists(initialization_path):
                raise FileNotFoundError(
                    f"Standard-PGD initialization graph does not exist: {initialization_path}"
                )
            init_adj = torch_adj_to_scipy(torch.load(initialization_path, map_location="cpu"))

            initialization_mode = "random"
        print(
            ">>> adaptive_pgd protocol: fixed gray-box surrogate; "
            f"epochs={args.adaptive_pgd_epochs}, inner_steps={args.adaptive_pgd_inner_steps}, "
            f"loss={args.adaptive_pgd_loss_type}, init={args.adaptive_pgd_initialization}, "
            f"selection={args.adaptive_pgd_selection}, "
            f"raw_weight={args.adaptive_pgd_raw_objective_weight}, non-training targets"
        )

        modified_adj, modified_features, attack_info = run_adaptive_pgd(
            adj,
            features,
            labels,
            idx_train=idx_train,
            idx_val=idx_val,
            idx_test=idx_test,
            n_perturbations=n_perturbations,
            seed=args.attack_seed,
            epochs=args.adaptive_pgd_epochs,
            hidden=proxy_config["hidden"],
            dropout=proxy_config["dropout"],
            lr=proxy_config["lr"],
            weight_decay=proxy_config["weight_decay"],
            loss_type=args.adaptive_pgd_loss_type,
            device=args.pgd_device,
            init_adj=init_adj,
            inner_steps=args.adaptive_pgd_inner_steps,
            attack_step_size=args.adaptive_pgd_step_size,
            struct_threshold=proxy_config["struct_threshold"],
            ppr_weight=proxy_config["ppr_weight"],
            feat_weight=proxy_config["feat_weight"],
            edge_temperature=args.adaptive_pgd_edge_temperature,
            node_anomaly_threshold=proxy_config["node_anomaly_threshold"],
            node_temperature=proxy_config["node_temperature"],
            trust_node_threshold=proxy_config["trust_node_threshold"],
            trust_loss_min_weight=proxy_config["trust_loss_min_weight"],
            trust_loss_power=proxy_config["trust_loss_power"],
            risk_penalty=0.0,
            raw_objective_weight=args.adaptive_pgd_raw_objective_weight,
            candidate_mode="all",
            initialization_mode=initialization_mode,
            target_scope="nontrain",
            selection_mode=args.adaptive_pgd_selection,
            knowledge_mode="graybox_fixed",
        )
        attack_info["requested_initialization_mode"] = args.adaptive_pgd_initialization
        attack_info["initialization_path"] = initialization_path
        attack_info["defense_defaults"] = proxy_config
        attack_info["proxy_config_source"] = "graybox_fixed"
    elif args.attack == "mettack":
        idx_train = torch.where(data.train_mask)[0].detach().cpu().numpy()
        idx_val = torch.where(data.val_mask)[0].detach().cpu().numpy()
        idx_test = torch.where(data.test_mask)[0].detach().cpu().numpy()
        idx_unlabeled = np.union1d(idx_val, idx_test)
        modified_adj, modified_features = run_mettack(
            adj, features, labels,
            idx_train=idx_train, idx_val=idx_val, idx_unlabeled=idx_unlabeled,
            n_perturbations=n_perturbations, seed=args.attack_seed,
            epochs=args.mettack_epochs, hidden=args.mettack_hidden, dropout=args.mettack_dropout,
            lr=args.mettack_lr, weight_decay=args.mettack_weight_decay,
            patience=args.mettack_patience, model_variant=args.mettack_model, device=args.mettack_device,
        )
    elif args.attack == "random":
        modified_adj = run_random_attack(
            adj, n_perturbations=n_perturbations, seed=args.attack_seed, attack_type=args.random_attack_type
        )
    else:
        raise ValueError(f"Unsupported attack: {args.attack}")

    modified_adj = normalize_binary_scipy_adj(modified_adj)
    output_path = attack_adj_path(
        dataset=args.dataset, attack=args.attack, ptb_rate=args.ptb_rate,
        attack_seed=args.attack_seed, attack_dir=args.attack_dir, data_tag=data_setting_tag(args),
    )
    output_feat_path = attack_feat_path(
        dataset=args.dataset, attack=args.attack, ptb_rate=args.ptb_rate,
        attack_seed=args.attack_seed, attack_dir=args.attack_dir, data_tag=data_setting_tag(args),
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(scipy_adj_to_torch_sparse(modified_adj), output_path)
    if modified_features is not None:
        torch.save(modified_features.detach().cpu().float(), output_feat_path)

    meta = {
        "dataset": args.dataset,
        "attack": args.attack,
        "ptb_rate": args.ptb_rate,
        "attack_seed": args.attack_seed,
        "data_source": args.data_source,
        "deeprobust_setting": args.deeprobust_setting,
        "split_seed": args.split_seed,
        "n_clean_edges": n_edges,
        "n_attacked_edges": int(modified_adj.nnz // 2),
        "n_perturbations": n_perturbations,
        "normalize_features_for_attack": int(normalize_for_attack),
        "random_attack_type": getattr(args, "random_attack_type", None),
        "mettack_mode": "structure_only" if args.attack == "mettack" else None,
        "mettack_device": getattr(args, "mettack_device", None),
        "pgd": attack_info if args.attack == "pgd" else {},
        "adaptive_pgd": attack_info if args.attack == "adaptive_pgd" else {},
        "pgd_device": getattr(args, "pgd_device", None),
        "pgd_epochs": getattr(args, "pgd_epochs", None),
        "pgd_loss_type": getattr(args, "pgd_loss_type", None),
        "mettack_surrogate": "pro_gnn_train_only_with_bias" if args.attack == "mettack" else None,
        "mettack_epochs": getattr(args, "mettack_epochs", None),
        "mettack_dropout": getattr(args, "mettack_dropout", None),
        "mettack_with_bias": True if args.attack == "mettack" else None,
        "mettack_uses_idx_val": False if args.attack == "mettack" else None,
        "output_path": output_path,
        "output_feat_path": output_feat_path if modified_features is not None else None,
    }
    meta_path = output_path.replace("_adj.pt", "_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved attacked adjacency: {output_path}")
    if modified_features is not None:
        print(f"Saved attacked features: {output_feat_path}")
    print(f"Saved attack metadata: {meta_path}")

if __name__ == "__main__":
    main()
