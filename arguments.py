

import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the ExRiskGNN classifier on purified graph artifacts."
    )

    parser.add_argument(
        "--dataset",
        default="cora",
        choices=["cora", "citeseer", "acm", "pubmed"],
    )
    parser.add_argument(
        "--attack",
        default="none",
        choices=["none", "adaptive_pgd", "dice", "mettack", "pgd", "random", "nipa"],
    )
    parser.add_argument("--ptb_rate", type=float, default=0.0)
    parser.add_argument("--attack_seed", type=int, default=15)
    parser.add_argument("--split_seed", type=int, default=15)
    parser.add_argument("--attack_dir", default="attacks")
    parser.add_argument("--artifact_tag", default="")
    parser.add_argument("--attack_adj_path", default="")
    parser.add_argument("--attack_feat_path", default="")
    parser.add_argument("--attack_label_path", default="")
    parser.add_argument("--attack_train_mask_path", default="")
    parser.add_argument("--attack_val_mask_path", default="")
    parser.add_argument("--attack_test_mask_path", default="")
    parser.add_argument("--data_source", default="deeprobust", choices=["deeprobust"])
    parser.add_argument("--deeprobust_setting", default="nettack", choices=["nettack"])
    parser.add_argument("--normalize_features", type=int, default=0, choices=[0, 1])

    parser.add_argument("--del_ratio_struct", type=float, default=0.10)
    parser.add_argument("--risk_lambda", type=float, default=0.70)
    parser.add_argument("--beta_attr", type=float, default=0.20)
    parser.add_argument("--feature_topk", type=int, default=128)
    parser.add_argument(
        "--struct_nn_weight_mode", default="sqrtdeg", choices=["uniform", "sqrtdeg"]
    )
    parser.add_argument(
        "--struct_prune_mode",
        default="threshold",
        choices=["ratio", "threshold", "soft_threshold"],
    )
    parser.add_argument(
        "--struct_decision_mode",
        default="fused",
        choices=["fused", "ppr_feat_guard", "local_adaptive"],
    )
    parser.add_argument("--struct_score_threshold", type=float, default=0.865)
    parser.add_argument("--struct_feat_threshold", type=float, default=0.35)
    parser.add_argument("--struct_score_ppr_weight", type=float, default=0.70)
    parser.add_argument("--struct_score_feat_weight", type=float, default=0.30)
    parser.add_argument(
        "--struct_ppr_direct_correction",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--struct_ppr_direct_scale", type=float, default=1.0)
    parser.add_argument(
        "--struct_ppr_edge_exclusion",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--attr_bottomk_ratio", type=float, default=0.20)
    parser.add_argument("--attr_expected_topk", type=int, default=128)
    parser.add_argument("--attr_expected_percentile", type=float, default=0.70)
    parser.add_argument("--attr_missing_weight", type=float, default=0.0)
    parser.add_argument("--struct_bottomk_ratio", type=float, default=0.10)
    parser.add_argument("--struct_min_degree", type=float, default=2.0)
    parser.add_argument("--attr_anomaly_weight", type=float, default=-1.0)
    parser.add_argument("--struct_anomaly_weight", type=float, default=-1.0)
    parser.add_argument("--edge_anomaly_weight", type=float, default=0.50)
    parser.add_argument("--edge_anomaly_top_ratio", type=float, default=0.10)
    parser.add_argument("--anomaly_threshold", type=float, default=0.70)

    parser.add_argument("--raw_graph", action="store_true")
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--disable_early_stopping", action="store_true")
    parser.add_argument("--log_every", type=int, default=0)
    parser.add_argument(
        "--trust_gate_mode",
        default="loss_reweight",
        choices=["none", "loss_reweight"],
    )
    parser.add_argument("--trust_node_threshold", type=float, default=0.40)
    parser.add_argument("--trust_loss_min_weight", type=float, default=0.30)
    parser.add_argument("--trust_loss_power", type=float, default=1.0)

    return parser.parse_args()
