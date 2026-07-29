import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.utils import from_scipy_sparse_matrix

NO_ATTACK = {"", "none", "clean"}
INJECTION_ATTACKS = {"nipa"}

def canonical_defense_attack_name(attack):
    return str(attack).lower()

ARTIFACT_DEFAULTS = {
    "del_ratio_struct": 0.10,
    "del_ratio_attr": 0.2,
    "attr_gamma": 0.7,
    "risk_lambda": 0.70,
    "beta_attr": 0.20,
    "feature_topk": 128,
    "struct_nn_weight_mode": "sqrtdeg",
    "struct_prune_mode": "threshold",
    "struct_decision_mode": "fused",
    "struct_score_threshold": 0.865,
    "struct_feat_threshold": 0.35,
    "struct_score_ppr_weight": 0.70,
    "struct_score_feat_weight": 0.30,
    "struct_ppr_direct_correction": True,
    "struct_ppr_direct_scale": 1.0,
    "struct_ppr_edge_exclusion": True,
    "data_source": "deeprobust",
    "deeprobust_setting": "nettack",
    "split_seed": 15,
    "trust_feature_preprocess": "none",
}

MODULE1_DATASET_ATTACK_DEFAULTS = {
    ("citeseer", "mettack"): {
        "struct_score_threshold": 0.845,
        "struct_score_ppr_weight": 0.90,
        "struct_score_feat_weight": 0.10,
        "beta_attr": 0.15,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("cora", "adaptive_pgd"): {
        "beta_attr": 0.30,
        "struct_score_threshold": 0.970,
        "struct_score_ppr_weight": 0.20,
        "struct_score_feat_weight": 0.80,
    },
    ("citeseer", "adaptive_pgd"): {
        "beta_attr": 0.30,
        "struct_score_threshold": 0.934,
        "struct_score_ppr_weight": 0.76,
        "struct_score_feat_weight": 0.24,
    },
}

MODULE1_DATASET_ATTACK_RATE_DEFAULTS = {
    ("acm", "pgd", 0.10): {
        "beta_attr": 0.20,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.75,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("acm", "pgd", 0.15): {
        "beta_attr": 0.20,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.80,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("acm", "pgd", 0.20): {
        "beta_attr": 0.20,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.70,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("acm", "random", 0.10): {
        "struct_score_threshold": 0.75,
    },
    ("acm", "random", 0.15): {
        "struct_score_threshold": 0.775,
    },
    ("acm", "random", 0.20): {
        "struct_score_threshold": 0.725,
    },
    ("acm", "dice", 0.10): {
        "struct_score_threshold": 0.825,
    },
    ("acm", "dice", 0.15): {
        "struct_score_threshold": 0.825,
    },
    ("acm", "dice", 0.20): {
        "struct_score_threshold": 0.825,
    },
    ("acm", "mettack", 0.10): {
        "struct_score_threshold": 0.70,
    },
    ("acm", "mettack", 0.15): {
        "struct_score_threshold": 0.68,
    },
    ("acm", "mettack", 0.20): {
        "struct_score_threshold": 0.70,
    },
    ("cora", "pgd", 0.10): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.85,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("cora", "pgd", 0.15): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.85,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("cora", "pgd", 0.20): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.80,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("cora", "dice", 0.20): {
        "struct_score_threshold": 0.855,
    },
    ("cora", "mettack", 0.20): {
        "struct_score_threshold": 0.75,
    },
    ("cora", "random", 0.10): {
        "struct_score_threshold": 0.865,
    },
    ("cora", "random", 0.15): {
        "struct_score_threshold": 0.865,
    },
    ("cora", "random", 0.20): {
        "struct_score_threshold": 0.845,
    },
    ("citeseer", "pgd", 0.10): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.88,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("citeseer", "pgd", 0.15): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.88,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("citeseer", "pgd", 0.20): {
        "beta_attr": 0.30,
        "struct_decision_mode": "fused",
        "struct_score_threshold": 0.88,
        "struct_feat_threshold": 0.35,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "feature_topk": 128,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("citeseer", "dice", 0.10): {
        "struct_score_threshold": 0.850,
    },
    ("citeseer", "dice", 0.15): {
        "struct_score_threshold": 0.87,
    },
    ("citeseer", "dice", 0.20): {
        "struct_score_threshold": 0.83,
    },
    ("citeseer", "random", 0.10): {
        "struct_score_threshold": 0.885,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.31,
        "feature_topk": 160,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 0.75,
    },
    ("citeseer", "random", 0.15): {
        "struct_score_threshold": 0.885,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.31,
        "feature_topk": 160,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 0.75,
    },
    ("citeseer", "random", 0.20): {
        "struct_score_threshold": 0.845,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.31,
        "feature_topk": 160,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 0.75,
    },
    ("pubmed", "dice", 0.05): {
        "struct_score_threshold": 0.80,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "dice", 0.10): {
        "struct_score_threshold": 0.70,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "dice", 0.15): {
        "struct_score_threshold": 0.70,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "dice", 0.20): {
        "struct_score_threshold": 0.70,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "random", 0.05): {
        "struct_score_threshold": 0.80,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "random", 0.10): {
        "struct_score_threshold": 0.80,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "random", 0.15): {
        "struct_score_threshold": 0.70,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
    ("pubmed", "random", 0.20): {
        "struct_score_threshold": 0.70,
        "struct_score_ppr_weight": 0.70,
        "struct_score_feat_weight": 0.30,
        "beta_attr": 0.20,
        "feature_topk": 64,
        "struct_nn_weight_mode": "sqrtdeg",
        "struct_ppr_direct_scale": 1.0,
    },
}

MODULE2_DEFAULTS = {
    "attr_bottomk_ratio": 0.2,
    "attr_expected_topk": 128,
    "attr_expected_percentile": 0.70,
    "attr_missing_weight": 0.0,
    "struct_bottomk_ratio": 0.1,
    "struct_min_degree": 2.0,
    "attr_anomaly_weight": -1.0,
    "struct_anomaly_weight": -1.0,
    "edge_anomaly_weight": 0.50,
    "edge_anomaly_top_ratio": 0.10,
    "anomaly_threshold": 0.70,
    "adaptive_threshold_k": 2.0,
    "trust_temperature": 0.10,
}

TRAIN_DEFAULTS = {
    "anomaly_threshold": 0.70,
    "edge_anomaly_weight": 0.50,
    "edge_anomaly_top_ratio": 0.10,
    "trust_gate_mode": "loss_reweight",
    "trust_node_threshold": 0.40,
    "trust_loss_min_weight": 0.30,
    "trust_loss_power": 1.0,
    "trust_feature_preprocess": "none",
    "hidden": 32,
    "dropout": 0.5,
    "lr": 0.01,
    "weight_decay": 0.0005,
    "epochs": 3000,
    "patience": 100,
}

TRAIN_DATASET_ATTACK_RATE_DEFAULTS = {
    ("citeseer", "pgd", 0.10): {
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("citeseer", "pgd", 0.15): {
        "anomaly_threshold": 0.70,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("citeseer", "pgd", 0.20): {
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("acm", "pgd", 0.10): {
        "anomaly_threshold": 0.70,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("acm", "pgd", 0.15): {
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("acm", "pgd", 0.20): {
        "anomaly_threshold": 0.60,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("cora", "pgd", 0.10): {
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 16,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("cora", "pgd", 0.15): {
        "anomaly_threshold": 0.60,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 16,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("cora", "pgd", 0.20): {
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 16,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 90,
    },
    ("cora", "random", 0.10): {
        "anomaly_threshold": 0.65,
        "trust_node_threshold": 0.35,
        "trust_loss_min_weight": 0.45,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.014,
        "weight_decay": 0.0010,
    },
    ("cora", "random", 0.15): {
        "anomaly_threshold": 0.70,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.72,
        "lr": 0.016,
        "weight_decay": 0.0010,
    },
    ("cora", "random", 0.20): {
        "anomaly_threshold": 0.70,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.70,
        "lr": 0.016,
        "weight_decay": 0.0010,
    },
    ("citeseer", "dice", 0.10): {
        "anomaly_threshold": 0.65,
        "trust_node_threshold": 0.30,
        "trust_loss_min_weight": 0.60,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.0155,
        "weight_decay": 0.0010,
    },
    ("citeseer", "dice", 0.15): {
        "anomaly_threshold": 0.70,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.60,
    },
    ("citeseer", "dice", 0.20): {
        "anomaly_threshold": 0.70,
        "trust_node_threshold": 0.30,
        "trust_loss_min_weight": 0.55,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.60,
    },
    ("pubmed", "dice", 0.05): {
        "anomaly_threshold": 0.55,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.30,
        "trust_loss_min_weight": 0.50,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "dice", 0.10): {
        "anomaly_threshold": 0.55,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.50,
        "trust_loss_min_weight": 0.50,
        "trust_loss_power": 1.0,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "dice", 0.15): {
        "anomaly_threshold": 0.70,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.50,
        "trust_loss_min_weight": 0.50,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "dice", 0.20): {
        "anomaly_threshold": 0.70,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.30,
        "trust_loss_min_weight": 0.20,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "random", 0.05): {
        "anomaly_threshold": 0.55,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.30,
        "trust_loss_min_weight": 0.50,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "random", 0.10): {
        "anomaly_threshold": 0.60,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.50,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "random", 0.15): {
        "anomaly_threshold": 0.70,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.20,
        "trust_loss_min_weight": 0.10,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.50,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("pubmed", "random", 0.20): {
        "anomaly_threshold": 0.60,
        "trust_gate_mode": "loss_reweight",
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.20,
        "trust_loss_power": 1.5,
        "hidden": 32,
        "dropout": 0.60,
        "lr": 0.010,
        "weight_decay": 0.0010,
        "epochs": 700,
        "patience": 80,
    },
    ("cora", "adaptive_pgd", 0.10): {
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.35,
        "trust_loss_power": 1.75,
        "hidden": 64,
        "dropout": 0.0,
        "lr": 0.0225,
        "weight_decay": 0.003,
        "epochs": 3000,
        "patience": 100,
    },
    ("cora", "adaptive_pgd", 0.15): {
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.35,
        "trust_loss_power": 1.75,
        "hidden": 64,
        "dropout": 0.0,
        "lr": 0.0225,
        "weight_decay": 0.003,
        "epochs": 3000,
        "patience": 100,
    },
    ("cora", "adaptive_pgd", 0.20): {
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.35,
        "trust_loss_power": 1.75,
        "hidden": 64,
        "dropout": 0.0,
        "lr": 0.0225,
        "weight_decay": 0.003,
        "epochs": 3000,
        "patience": 100,
    },
    ("citeseer", "adaptive_pgd", 0.10): {
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.15,
        "trust_loss_power": 2.0,
        "hidden": 64,
        "dropout": 0.92,
        "lr": 0.0055,
        "weight_decay": 0.021,
        "epochs": 3000,
        "patience": 100,
    },
    ("citeseer", "adaptive_pgd", 0.15): {
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.15,
        "trust_loss_power": 2.0,
        "hidden": 64,
        "dropout": 0.92,
        "lr": 0.0055,
        "weight_decay": 0.021,
        "epochs": 3000,
        "patience": 100,
    },
    ("citeseer", "adaptive_pgd", 0.20): {
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.15,
        "trust_loss_power": 2.0,
        "hidden": 64,
        "dropout": 0.92,
        "lr": 0.0055,
        "weight_decay": 0.021,
        "epochs": 3000,
        "patience": 100,
    },
}

MODULE2_DATASET_ATTACK_RATE_DEFAULTS = {
    ("citeseer", "pgd", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("citeseer", "pgd", 0.15): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.70,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("citeseer", "pgd", 0.20): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("acm", "pgd", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.70,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("acm", "pgd", 0.15): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("acm", "pgd", 0.20): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.60,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "pgd", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "pgd", 0.15): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.60,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "pgd", 0.20): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "edge_anomaly_weight": 0.70,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "dice", 0.10): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("cora", "dice", 0.15): {
        "adaptive_threshold_k": 1.5,
        "trust_temperature": 0.08,
    },
    ("cora", "dice", 0.20): {
        "adaptive_threshold_k": 0.5,
        "trust_temperature": 0.05,
    },
    ("cora", "random", 0.10): {
        "adaptive_threshold_k": 1.5,
        "anomaly_threshold": 0.65,
        "trust_temperature": 0.08,
    },
    ("cora", "random", 0.15): {
        "adaptive_threshold_k": 1.0,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.05,
    },
    ("cora", "random", 0.20): {
        "adaptive_threshold_k": 1.5,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.08,
    },
    ("acm", "mettack", 0.10): {
        "adaptive_threshold_k": 1.5,
        "trust_temperature": 0.05,
    },
    ("acm", "mettack", 0.15): {
        "adaptive_threshold_k": 1.0,
        "trust_temperature": 0.05,
    },
    ("acm", "dice", 0.10): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("acm", "dice", 0.15): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("acm", "dice", 0.20): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("acm", "random", 0.10): {
        "adaptive_threshold_k": 3.0,
        "trust_temperature": 0.08,
    },
    ("acm", "random", 0.15): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("acm", "random", 0.20): {
        "adaptive_threshold_k": 2.0,
        "trust_temperature": 0.08,
    },
    ("citeseer", "dice", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.65,
        "trust_temperature": 0.080,
    },
    ("citeseer", "dice", 0.15): {
        "adaptive_threshold_k": 0.55,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.030,
    },
    ("citeseer", "dice", 0.20): {
        "adaptive_threshold_k": 0.50,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.040,
    },
    ("pubmed", "dice", 0.05): {
        "adaptive_threshold_k": 2.0,
        "anomaly_threshold": 0.55,
        "trust_temperature": 0.10,
    },
    ("pubmed", "dice", 0.10): {
        "adaptive_threshold_k": 2.0,
        "anomaly_threshold": 0.55,
        "trust_temperature": 0.10,
    },
    ("pubmed", "dice", 0.15): {
        "adaptive_threshold_k": 2.0,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.10,
    },
    ("pubmed", "dice", 0.20): {
        "adaptive_threshold_k": 2.0,
        "anomaly_threshold": 0.70,
        "trust_temperature": 0.10,
    },
    ("cora", "adaptive_pgd", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "adaptive_pgd", 0.15): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("cora", "adaptive_pgd", 0.20): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.55,
        "edge_anomaly_weight": 0.78,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("citeseer", "adaptive_pgd", 0.10): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("citeseer", "adaptive_pgd", 0.15): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
    ("citeseer", "adaptive_pgd", 0.20): {
        "adaptive_threshold_k": 0.0,
        "anomaly_threshold": 0.45,
        "edge_anomaly_weight": 0.055,
        "edge_anomaly_top_ratio": 0.10,
        "trust_temperature": 0.10,
    },
}

def _rate_key(value):
    return round(float(value), 2)

def _cli_option_was_provided(key):
    key = str(key)
    underscore = f"--{key}"
    hyphen = f"--{key.replace('_', '-')}"
    options = {underscore, hyphen, f"--no-{key}", f"--no-{key.replace('_', '-')}"}
    for raw in sys.argv[1:]:
        token = str(raw).split("=", 1)[0]
        if token in options:
            return True
    return False

def _apply_defaults_if_unset(args, overrides, defaults):
    applied = {}
    for key, value in overrides.items():
        current = getattr(args, key, None)
        default = defaults.get(key)
        if current == default and not _cli_option_was_provided(key):
            setattr(args, key, value)
            applied[key] = value
    return applied

def apply_module1_dataset_attack_defaults(args):
    dataset = str(getattr(args, "dataset", "")).lower()
    attack = canonical_defense_attack_name(getattr(args, "attack", ""))
    ptb_rate = _rate_key(getattr(args, "ptb_rate", 0.0))
    overrides = {}
    overrides.update(MODULE1_DATASET_ATTACK_DEFAULTS.get((dataset, attack), {}))
    overrides.update(MODULE1_DATASET_ATTACK_RATE_DEFAULTS.get((dataset, attack, ptb_rate), {}))
    if not overrides:
        return args

    applied = _apply_defaults_if_unset(args, overrides, ARTIFACT_DEFAULTS)

    if applied:
        shown = ", ".join(f"{key}={value}" for key, value in applied.items())
        print(f"[module1 defaults] {dataset}/{attack}/ptb{ptb_rate:g}: {shown}", flush=True)
    return args

def apply_train_dataset_attack_defaults(args):
    dataset = str(getattr(args, "dataset", "")).lower()
    attack = canonical_defense_attack_name(getattr(args, "attack", ""))
    ptb_rate = _rate_key(getattr(args, "ptb_rate", 0.0))
    overrides = dict(TRAIN_DATASET_ATTACK_RATE_DEFAULTS.get((dataset, attack, ptb_rate), {}))
    if not overrides:
        return args

    applied = _apply_defaults_if_unset(args, overrides, TRAIN_DEFAULTS)

    if applied:
        shown = ", ".join(f"{key}={value}" for key, value in applied.items())
        print(f"[train defaults] {dataset}/{attack}/ptb{ptb_rate:g}: {shown}", flush=True)
    return args

def apply_module2_dataset_attack_defaults(args):
    dataset = str(getattr(args, "dataset", "")).lower()
    attack = canonical_defense_attack_name(getattr(args, "attack", ""))
    ptb_rate = _rate_key(getattr(args, "ptb_rate", 0.0))
    overrides = dict(MODULE2_DATASET_ATTACK_RATE_DEFAULTS.get((dataset, attack, ptb_rate), {}))
    if not overrides:
        return args

    applied = _apply_defaults_if_unset(args, overrides, MODULE2_DEFAULTS)

    if applied:
        shown = ", ".join(f"{key}={value}" for key, value in applied.items())
        print(f"[module2 defaults] {dataset}/{attack}/ptb{ptb_rate:g}: {shown}", flush=True)
    return args

def graybox_fixed_proxy_config():

    return {
        "struct_threshold": 0.85,
        "ppr_weight": 0.50,
        "feat_weight": 0.50,
        "node_anomaly_threshold": 0.65,
        "node_temperature": 0.10,
        "trust_node_threshold": 0.40,
        "trust_loss_min_weight": 0.30,
        "trust_loss_power": 2.0,
        "hidden": 16,
        "dropout": 0.5,
        "lr": 0.01,
        "weight_decay": 5e-4,
    }

def format_float(value):
    return str(value).replace(".", "p")

def data_setting_tag(args):
    source = str(getattr(args, "data_source", ARTIFACT_DEFAULTS["data_source"])).lower()
    if source == "deeprobust":
        setting = str(getattr(args, "deeprobust_setting", ARTIFACT_DEFAULTS["deeprobust_setting"])).lower()
        split_seed = int(getattr(args, "split_seed", ARTIFACT_DEFAULTS["split_seed"]))
        return f"deeprobust_{setting}_s{split_seed}"
    return source

def compact_data_setting_tag(args):
    return data_setting_tag(args).replace("deeprobust_", "dr_")

def rate_to_percent_label(rate):
    percent = float(rate) * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"{int(round(percent))}%"
    return f"{percent:.2f}%"

def rate_to_folder(rate):
    return rate_to_percent_label(rate).replace("%", "_percent")

def attack_is_enabled(args):
    attack = str(getattr(args, "attack", "none")).lower()
    if attack in NO_ATTACK:
        return False
    if attack in INJECTION_ATTACKS:
        return True
    return float(getattr(args, "ptb_rate", 0.0)) > 0.0

def structure_attack_is_enabled(args):
    return attack_is_enabled(args)

def attack_tag(args):
    if not attack_is_enabled(args):
        return ""
    attack = str(args.attack).lower()
    seed = int(getattr(args, "attack_seed", 15))
    if attack in INJECTION_ATTACKS:
        return f"{attack}_injection_s{seed}"
    rate = format_float(float(args.ptb_rate))
    return f"{attack}_ptb{rate}_s{seed}"

def prefix_with_attack(args, base_prefix):
    tag = attack_tag(args)
    if not tag:
        return base_prefix
    return f"{tag}_{base_prefix}"

def artifact_base_prefix(args, include_extended=True):
    data_tag = compact_data_setting_tag(args)
    del_s = format_float(float(getattr(args, "del_ratio_struct", ARTIFACT_DEFAULTS["del_ratio_struct"])))
    del_a = format_float(float(getattr(args, "del_ratio_attr", ARTIFACT_DEFAULTS["del_ratio_attr"])))
    gamma = format_float(float(getattr(args, "attr_gamma", ARTIFACT_DEFAULTS["attr_gamma"])))

    base = f"{data_tag}_ds{del_s}_da{del_a}_g{gamma}"
    if not include_extended:
        return base

    risk_lambda = format_float(float(getattr(args, "risk_lambda", ARTIFACT_DEFAULTS["risk_lambda"])))
    beta_attr = format_float(float(getattr(args, "beta_attr", ARTIFACT_DEFAULTS["beta_attr"])))
    feature_topk = int(getattr(args, "feature_topk", ARTIFACT_DEFAULTS["feature_topk"]))
    struct_nn_weight_mode = str(getattr(args, "struct_nn_weight_mode", ARTIFACT_DEFAULTS["struct_nn_weight_mode"])).lower()
    struct_prune_mode = str(getattr(args, "struct_prune_mode", ARTIFACT_DEFAULTS["struct_prune_mode"])).lower()
    struct_decision_mode = str(getattr(args, "struct_decision_mode", ARTIFACT_DEFAULTS["struct_decision_mode"])).lower()
    struct_score_threshold = format_float(
        float(getattr(args, "struct_score_threshold", ARTIFACT_DEFAULTS["struct_score_threshold"]))
    )
    struct_feat_threshold = format_float(
        float(getattr(args, "struct_feat_threshold", ARTIFACT_DEFAULTS["struct_feat_threshold"]))
    )
    struct_score_ppr_weight = format_float(
        float(getattr(args, "struct_score_ppr_weight", ARTIFACT_DEFAULTS["struct_score_ppr_weight"]))
    )
    struct_score_feat_weight = format_float(
        float(getattr(args, "struct_score_feat_weight", ARTIFACT_DEFAULTS["struct_score_feat_weight"]))
    )
    struct_ppr_direct_correction = int(
        bool(getattr(args, "struct_ppr_direct_correction", ARTIFACT_DEFAULTS["struct_ppr_direct_correction"]))
    )
    struct_ppr_direct_scale = format_float(
        float(getattr(args, "struct_ppr_direct_scale", ARTIFACT_DEFAULTS["struct_ppr_direct_scale"]))
    )
    struct_ppr_edge_exclusion = int(
        bool(getattr(args, "struct_ppr_edge_exclusion", ARTIFACT_DEFAULTS["struct_ppr_edge_exclusion"]))
    )
    prefix = (
        f"{base}_rl{risk_lambda}_ba{beta_attr}_tk{feature_topk}"
        f"_snw{struct_nn_weight_mode}_spm{struct_prune_mode}_sdm{struct_decision_mode}"
        f"_st{struct_score_threshold}_sft{struct_feat_threshold}"
        f"_spw{struct_score_ppr_weight}_sfw{struct_score_feat_weight}"
        f"_spdc{struct_ppr_direct_correction}_spds{struct_ppr_direct_scale}_spex{struct_ppr_edge_exclusion}"
    )
    return prefix

def artifact_prefix(args, include_attack=True, include_extended=True):
    artifact_tag = str(getattr(args, "artifact_tag", "") or "").strip()
    if artifact_tag:
        return artifact_tag
    base = artifact_base_prefix(args, include_extended=include_extended)
    return prefix_with_attack(args, base) if include_attack else base

def module2_suffix(args):
    threshold = format_float(float(getattr(args, "anomaly_threshold", MODULE2_DEFAULTS["anomaly_threshold"])))
    attr_bottomk = format_float(float(getattr(args, "attr_bottomk_ratio", MODULE2_DEFAULTS["attr_bottomk_ratio"])))
    attr_expected_topk = int(getattr(args, "attr_expected_topk", MODULE2_DEFAULTS["attr_expected_topk"]))
    attr_expected_percentile = format_float(
        float(getattr(args, "attr_expected_percentile", MODULE2_DEFAULTS["attr_expected_percentile"]))
    )
    attr_missing_weight = format_float(
        float(getattr(args, "attr_missing_weight", MODULE2_DEFAULTS["attr_missing_weight"]))
    )
    struct_bottomk = format_float(float(getattr(args, "struct_bottomk_ratio", MODULE2_DEFAULTS["struct_bottomk_ratio"])))
    struct_min_degree = format_float(float(getattr(args, "struct_min_degree", MODULE2_DEFAULTS["struct_min_degree"])))
    attr_anomaly_weight_value = float(
        getattr(args, "attr_anomaly_weight", MODULE2_DEFAULTS["attr_anomaly_weight"])
    )
    struct_anomaly_weight_value = float(
        getattr(args, "struct_anomaly_weight", MODULE2_DEFAULTS["struct_anomaly_weight"])
    )
    edge_anomaly_weight = format_float(float(getattr(args, "edge_anomaly_weight", MODULE2_DEFAULTS["edge_anomaly_weight"])))
    edge_anomaly_top_ratio = format_float(float(getattr(args, "edge_anomaly_top_ratio", MODULE2_DEFAULTS["edge_anomaly_top_ratio"])))
    if attr_anomaly_weight_value >= 0.0 or struct_anomaly_weight_value >= 0.0:
        attr_anomaly_weight = format_float(max(0.0, attr_anomaly_weight_value))
        struct_anomaly_weight = format_float(max(0.0, struct_anomaly_weight_value))
        return (
            f"e2w_aw{attr_anomaly_weight}_sw{struct_anomaly_weight}"
            f"_ew{edge_anomaly_weight}_t{threshold}"
        )
    return (
        f"e2_node_selfedge_ab{attr_bottomk}_aek{attr_expected_topk}_aep{attr_expected_percentile}"
        f"_amw{attr_missing_weight}_sb{struct_bottomk}_sd{struct_min_degree}"
        f"_eaw{edge_anomaly_weight}_eat{edge_anomaly_top_ratio}_t{threshold}"
    )

def module2_artifact_prefix(args, include_attack=True, include_extended=True):
    artifact_tag = str(getattr(args, "artifact_tag", "") or "").strip()
    if artifact_tag:
        return f"{artifact_tag}_module2"
    return f"{artifact_prefix(args, include_attack=include_attack, include_extended=include_extended)}_{module2_suffix(args)}"

def log_dir_for_run(dataset, attack="none", ptb_rate=0.0, log_root="logs"):
    dataset = str(dataset).lower()
    attack = str(attack).lower()
    if attack in INJECTION_ATTACKS:
        return os.path.join(log_root, dataset, attack, "injection")
    if attack in NO_ATTACK or (float(ptb_rate) <= 0.0):
        return os.path.join(log_root, dataset, "clean")
    return os.path.join(log_root, dataset, attack, rate_to_folder(ptb_rate))

def log_dir_from_args(args, dataset=None, log_root="logs"):
    if dataset is None:
        dataset = getattr(args, "dataset")
    return log_dir_for_run(
        dataset=dataset,
        attack=getattr(args, "attack", "none"),
        ptb_rate=getattr(args, "ptb_rate", 0.0),
        log_root=log_root,
    )

def attack_adj_path(
    dataset,
    attack,
    ptb_rate,
    attack_seed=15,
    attack_dir="attacks",
    data_tag=None,
):
    attack = str(attack).lower()
    rate = format_float(float(ptb_rate))
    filename = f"{attack}_ptb{rate}_s{int(attack_seed)}_adj.pt"
    if data_tag:
        return os.path.join(attack_dir, str(data_tag).lower(), str(dataset).lower(), filename)
    return os.path.join(attack_dir, str(dataset).lower(), filename)

def attack_feat_path(
    dataset,
    attack,
    ptb_rate,
    attack_seed=15,
    attack_dir="attacks",
    data_tag=None,
):
    attack = str(attack).lower()
    rate = format_float(float(ptb_rate))
    filename = f"{attack}_ptb{rate}_s{int(attack_seed)}_feat.pt"
    if data_tag:
        return os.path.join(attack_dir, str(data_tag).lower(), str(dataset).lower(), filename)
    return os.path.join(attack_dir, str(dataset).lower(), filename)

def edge_index_to_scipy_adj(edge_index, num_nodes):
    edge_index = edge_index.detach().cpu()
    rows = edge_index[0].numpy().astype(np.int64)
    cols = edge_index[1].numpy().astype(np.int64)
    data = np.ones(rows.shape[0], dtype=np.float32)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    adj = adj + adj.T
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1.0
    return adj.tocsr()

def scipy_adj_to_torch_sparse(adj):
    adj = adj.tocoo()
    indices = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64))
    values = torch.from_numpy(adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, adj.shape).coalesce()

def torch_adj_to_scipy(adj):
    if adj.is_sparse:
        adj = adj.coalesce().cpu()
        rows = adj.indices()[0].numpy()
        cols = adj.indices()[1].numpy()
        values = adj.values().numpy()
        return sp.coo_matrix((values, (rows, cols)), shape=tuple(adj.shape)).tocsr()
    dense = adj.detach().cpu().numpy()
    return sp.csr_matrix(dense)

def normalize_binary_scipy_adj(adj):
    adj = adj.tocsr()
    adj = adj + adj.T
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1.0
    return adj.tocsr()

def _attack_meta_path(path):
    if path.endswith("_adj_raw.pt"):
        return path[:-len("_adj_raw.pt")] + "_meta.json"
    if path.endswith("_adj.pt"):
        return path[:-len("_adj.pt")] + "_meta.json"
    if path.endswith("_feat.pt"):
        return path[:-len("_feat.pt")] + "_meta.json"
    return os.path.splitext(path)[0] + "_meta.json"

def _validate_attack_metadata(args, artifact_path):
    meta_path = _attack_meta_path(artifact_path)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Attack metadata not found: {meta_path}. "
            "Regenerate the attack artifact with python -m attack.generate so dataset/attack settings can be checked."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    attack_name = str(getattr(args, "attack", "none")).lower()
    expected = {
        "dataset": str(getattr(args, "dataset")).lower(),
        "attack": attack_name,
        "attack_seed": int(getattr(args, "attack_seed", ARTIFACT_DEFAULTS["split_seed"])),
    }
    if attack_name == "nipa":
        expected["split_seed"] = int(getattr(args, "split_seed", ARTIFACT_DEFAULTS["split_seed"]))
    else:
        expected["deeprobust_setting"] = str(
            getattr(args, "deeprobust_setting", ARTIFACT_DEFAULTS["deeprobust_setting"])
        ).lower()
    errors = []
    for key, value in expected.items():
        got = meta.get(key)
        got_cmp = str(got).lower() if isinstance(value, str) else got
        if got_cmp != value:
            errors.append(f"{key}: expected {value}, got {got}")

    if attack_name not in INJECTION_ATTACKS:
        expected_rate = float(getattr(args, "ptb_rate", 0.0))
        got_rate = float(meta.get("ptb_rate", -1.0))
        if abs(got_rate - expected_rate) > 1e-12:
            errors.append(f"ptb_rate: expected {expected_rate}, got {meta.get('ptb_rate')}")

    if attack_name != "nipa":
        expected_normalize = int(getattr(args, "normalize_features", 0))
        got_normalize = meta.get("normalize_features_for_attack")
        if got_normalize is None or int(got_normalize) != expected_normalize:
            errors.append(f"normalize_features_for_attack: expected {expected_normalize}, got {got_normalize}")

    if errors:
        detail = "; ".join(errors)
        raise ValueError(f"Attack artifact metadata mismatch for {artifact_path}: {detail}")
    return meta

def load_attack_adj_scipy(args, num_nodes=None):
    path = getattr(args, "attack_adj_path", "")
    attack_name = str(getattr(args, "attack", "none")).lower()
    if attack_name in INJECTION_ATTACKS and not path:
        raise ValueError(
            "Node-injection artifacts are target-specific; pass --attack_adj_path explicitly."
        )
    if not path:
        path = attack_adj_path(
            dataset=getattr(args, "dataset"),
            attack=getattr(args, "attack"),
            ptb_rate=getattr(args, "ptb_rate"),
            attack_seed=getattr(args, "attack_seed", 15),
            attack_dir=getattr(args, "attack_dir", "attacks"),
            data_tag=data_setting_tag(args),
        )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Attack adjacency not found: {path}\n"
            "Run first: python -m attack.generate --dataset DATASET --attack ATTACK --ptb_rate RATE"
        )
    _validate_attack_metadata(args, path)
    tensor = torch.load(path, map_location="cpu")
    adj = torch_adj_to_scipy(tensor)
    adj = normalize_binary_scipy_adj(adj)
    if num_nodes is not None:
        if attack_name in INJECTION_ATTACKS:
            if adj.shape[0] != adj.shape[1] or adj.shape[0] <= num_nodes:
                raise ValueError(
                    f"Injection adjacency shape {adj.shape} must be square and larger than the original {num_nodes} nodes"
                )
        elif adj.shape != (num_nodes, num_nodes):
            raise ValueError(f"Attack adjacency shape {adj.shape} does not match expected {(num_nodes, num_nodes)}")
    return adj, path

def _row_normalize_feature_tensor(x):
    if x.is_sparse:
        x = x.to_dense()
    x = x.detach().cpu().float()
    row_sum = x.sum(dim=1, keepdim=True)
    row_sum = torch.clamp(row_sum, min=1e-12)
    return x / row_sum

def load_attack_features_tensor(args, num_nodes=None, num_features=None, normalize_rows=True):
    path = getattr(args, "attack_feat_path", "")
    attack_name = str(getattr(args, "attack", "none")).lower()
    if attack_name in INJECTION_ATTACKS and not path:
        raise ValueError(
            "Node-injection artifacts include injected features; pass --attack_feat_path explicitly."
        )
    if not path:
        path = attack_feat_path(
            dataset=getattr(args, "dataset"),
            attack=getattr(args, "attack"),
            ptb_rate=getattr(args, "ptb_rate"),
            attack_seed=getattr(args, "attack_seed", 15),
            attack_dir=getattr(args, "attack_dir", "attacks"),
            data_tag=data_setting_tag(args),
        )
    if not os.path.exists(path):
        return None, path
    _validate_attack_metadata(args, path)
    tensor = torch.load(path, map_location="cpu")
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)
    if tensor.is_sparse:
        tensor = tensor.to_dense()
    tensor = tensor.detach().cpu().float()
    if num_nodes is not None:
        if attack_name in INJECTION_ATTACKS:
            if tensor.size(0) <= num_nodes:
                raise ValueError(
                    f"Injection features rows {tensor.size(0)} must exceed original node count {num_nodes}"
                )
        elif tensor.size(0) != num_nodes:
            raise ValueError(f"Attack features rows {tensor.size(0)} do not match expected {num_nodes}")
    if num_features is not None and tensor.size(1) != num_features:
        raise ValueError(f"Attack features cols {tensor.size(1)} do not match expected {num_features}")
    if normalize_rows:
        tensor = _row_normalize_feature_tensor(tensor)
    return tensor, path

def apply_attack_to_data(data, args):
    if not attack_is_enabled(args):
        return None
    adj, path = load_attack_adj_scipy(args, num_nodes=data.num_nodes)
    original_num_nodes = int(data.num_nodes)
    attacked_num_nodes = int(adj.shape[0])
    edge_index, _ = from_scipy_sparse_matrix(adj)
    data.edge_index = edge_index.long()
    print(f"🔁 Using attacked graph from: {path}")

    feat_tensor, feat_path = load_attack_features_tensor(
        args,
        num_nodes=data.num_nodes,
        num_features=data.x.size(1),
        normalize_rows=bool(getattr(args, "normalize_features", True)),
    )
    if feat_tensor is not None:
        if attacked_num_nodes != int(feat_tensor.size(0)):
            raise ValueError(
                f"Attacked adjacency has {attacked_num_nodes} nodes but attacked features have {feat_tensor.size(0)} rows"
            )
        data.x = feat_tensor
        print(f"🔁 Using attacked features from: {feat_path}")
    if attacked_num_nodes > original_num_nodes:
        added = attacked_num_nodes - original_num_nodes
        attack_name = str(getattr(args, "attack", "none")).lower()
        if attack_name == "nipa":
            companion_specs = {
                "y": ("attack_label_path", torch.long),
                "train_mask": ("attack_train_mask_path", torch.bool),
                "val_mask": ("attack_val_mask_path", torch.bool),
                "test_mask": ("attack_test_mask_path", torch.bool),
            }
            loaded = {}
            for target_name, (arg_name, dtype) in companion_specs.items():
                companion_path = str(getattr(args, arg_name, "") or "")
                if not companion_path:
                    raise ValueError(f"NIPA requires --{arg_name.replace('_', '-')} with the full attacked tensor")
                if not os.path.exists(companion_path):
                    raise FileNotFoundError(f"NIPA companion artifact not found: {companion_path}")
                tensor = torch.load(companion_path, map_location="cpu")
                if not torch.is_tensor(tensor):
                    tensor = torch.as_tensor(tensor)
                tensor = tensor.detach().cpu().to(dtype=dtype).flatten()
                if tensor.numel() != attacked_num_nodes:
                    raise ValueError(
                        f"NIPA {target_name} size {tensor.numel()} does not match attacked nodes {attacked_num_nodes}"
                    )
                loaded[target_name] = tensor
            injected_slice = slice(original_num_nodes, attacked_num_nodes)
            if not bool(loaded["train_mask"][injected_slice].all()):
                raise ValueError("Every labeled NIPA injected node must be present in the training mask")
            if bool(loaded["val_mask"][injected_slice].any()) or bool(loaded["test_mask"][injected_slice].any()):
                raise ValueError("NIPA injected nodes must not be included in validation or test masks")
            if bool((loaded["y"][injected_slice] < 0).any()):
                raise ValueError("NIPA injected nodes must have non-negative training labels")
            data.y = loaded["y"]
            data.train_mask = loaded["train_mask"]
            data.val_mask = loaded["val_mask"]
            data.test_mask = loaded["test_mask"]
            print(f"🔁 Expanded graph with {added} labeled NIPA training nodes")
        else:
            for mask_name in ("train_mask", "val_mask", "test_mask"):
                mask = getattr(data, mask_name)
                padding = torch.zeros(added, dtype=torch.bool, device=mask.device)
                setattr(data, mask_name, torch.cat([mask, padding], dim=0))
            if hasattr(data, "y") and data.y is not None:
                label_padding = torch.full((added,), -1, dtype=data.y.dtype, device=data.y.device)
                data.y = torch.cat([data.y, label_padding], dim=0)
            print(f"🔁 Expanded graph with {added} unlabeled injected nodes")
        data.num_nodes = attacked_num_nodes
        data.original_num_nodes = original_num_nodes
        data.injected_node_mask = torch.cat([
            torch.zeros(original_num_nodes, dtype=torch.bool),
            torch.ones(added, dtype=torch.bool),
        ])
    return path

def scipy_adj_to_edge_arrays(adj):
    adj = normalize_binary_scipy_adj(adj).tocoo()
    return adj.row.astype(np.int64), adj.col.astype(np.int64)
