

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import arguments
from attack.utils import (
    apply_attack_to_data,
    apply_module1_dataset_attack_defaults,
    apply_train_dataset_attack_defaults,
    artifact_prefix,
    attack_tag,
    module2_artifact_prefix,
    log_dir_from_args,
)
from data_load import load_data
from early_stop import EarlyStopping, Stop_args
from models import GCN
from utils import accuracy, normalize_adj_torch, setup_seed

args = arguments.parse_args()
args = apply_module1_dataset_attack_defaults(args)
args = apply_train_dataset_attack_defaults(args)

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple MPS")
elif torch.cuda.is_available():
    device = torch.device("cuda:0")
    print("Using NVIDIA CUDA")
else:
    device = torch.device("cpu")
    print("Using CPU")
print(f"Device: {device}")

def artifact_path(dataset, suffix):
    return os.path.join("gw2", dataset.lower(), f"{artifact_prefix(args)}_{suffix}")

def module2_artifact_path(dataset, suffix):
    prefix = module2_artifact_prefix(args)
    return os.path.join("gw2", dataset.lower(), f"{prefix}_{suffix}")

def sparse_eye(num_nodes, dtype=torch.float32):
    idx = torch.arange(num_nodes, dtype=torch.long)
    return torch.sparse_coo_tensor(
        torch.stack([idx, idx]),
        torch.ones(num_nodes, dtype=dtype),
        (num_nodes, num_nodes),
    ).coalesce()

def load_node_trust(num_nodes):
    path = module2_artifact_path(args.dataset, "node_trust_score.pt")
    print(f"Loading node trustworthiness: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m module2.refine` for this setting first."
        )
    trust = torch.load(path, map_location="cpu")
    trust = torch.as_tensor(trust).detach().cpu().float().flatten()
    if trust.numel() != num_nodes:
        raise ValueError(
            f"Node-trust length {trust.numel()} does not match {num_nodes} graph nodes."
        )
    return trust.clamp(0.0, 1.0)

def load_purified_adjacency(num_nodes):
    path = artifact_path(args.dataset, "A_hybrid.pt")
    print(f"Loading purified graph: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m module1.hetero_ppr_refine` first."
        )

    adj = torch.load(path, map_location="cpu")
    if adj.is_sparse:
        adj = adj.coalesce()
        idx = adj.indices()
        mask = (idx[0] < num_nodes) & (idx[1] < num_nodes)
        idx = idx[:, mask]
        adj = torch.sparse_coo_tensor(
            idx,
            adj.values()[mask].float(),
            (num_nodes, num_nodes),
        ).coalesce()
        adj = (adj + adj.transpose(0, 1)).coalesce()
        adj = torch.sparse_coo_tensor(
            adj.indices(),
            torch.ones_like(adj.values(), dtype=torch.float32),
            adj.shape,
        ).coalesce()
    else:
        adj = adj[:num_nodes, :num_nodes].float()
        adj = torch.maximum(adj, adj.t()).clamp_min(0.0)
        adj.fill_diagonal_(0.0)
    return adj

def prepare_defense_adjacency(num_nodes):
    adj = load_purified_adjacency(num_nodes)
    gate_mode = args.trust_gate_mode

    if gate_mode == "none":
        args._node_loss_weights = None
        if adj.is_sparse:
            adj = (adj.coalesce() + sparse_eye(num_nodes, adj.values().dtype)).coalesce()
        else:
            adj.fill_diagonal_(0.0)
            adj = adj + torch.eye(num_nodes, dtype=adj.dtype)
        print("Node-risk loss reweighting disabled (stage-one-only ablation).")
    else:
        trust = load_node_trust(num_nodes)
        cutoff = 1.0 - float(args.trust_node_threshold)
        abnormal = trust < cutoff
        if abnormal.any():
            weights = (
                float(args.trust_loss_min_weight)
                + (1.0 - float(args.trust_loss_min_weight))
                * trust.pow(float(args.trust_loss_power))
            ).clamp(0.0, 1.0)
            weights[~abnormal] = 1.0
        else:
            weights = torch.ones_like(trust)
        args._node_loss_weights = weights
        print(
            "Node-risk loss weights: "
            f"mean={weights.mean().item():.4f}, min={weights.min().item():.4f}, "
            f"low_trust_nodes={int(abnormal.sum())}"
        )
        if adj.is_sparse:
            adj = (adj.coalesce() + sparse_eye(num_nodes, adj.values().dtype)).coalesce()
        else:
            adj.fill_diagonal_(0.0)
            adj = adj + torch.eye(num_nodes, dtype=adj.dtype)

    normalized = normalize_adj_torch(adj)
    if device.type == "mps" and normalized.is_sparse:
        normalized = normalized.to_dense()
    return normalized.to(device)

def raw_adjacency(data):
    edge_index = data.edge_index.detach().cpu()
    values = torch.ones(edge_index.size(1), dtype=torch.float32)
    adj = torch.sparse_coo_tensor(
        edge_index, values, (data.num_nodes, data.num_nodes)
    ).coalesce()
    adj = (adj + adj.transpose(0, 1)).coalesce()
    adj = torch.sparse_coo_tensor(
        adj.indices(), torch.ones_like(adj.values()), adj.shape
    ).coalesce()
    adj = (adj + sparse_eye(data.num_nodes, adj.values().dtype)).coalesce()
    normalized = normalize_adj_torch(adj)
    if device.type == "mps" and normalized.is_sparse:
        normalized = normalized.to_dense()
    return normalized.to(device)

def fit_model(features, labels, adj, idx_train, idx_val, idx_test, num_classes):
    model = GCN(
        nfeat=features.shape[1],
        nhid=args.hidden,
        nclass=num_classes,
        dropout=args.dropout,
        num_layers=args.num_layers,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    early_stopping = None
    if not args.disable_early_stopping:
        early_stopping = EarlyStopping(
            model, **Stop_args(patience=args.patience, max_epochs=args.epochs)
        )

    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        _, output = model(x=features, adj=adj)
        shuffled = idx_train[torch.randperm(len(idx_train))]
        weights_all = getattr(args, "_node_loss_weights", None)
        if args.trust_gate_mode == "loss_reweight" and weights_all is not None:
            weights = weights_all.to(output.device)[shuffled]
            per_node = F.nll_loss(
                output[shuffled], labels[shuffled], reduction="none"
            )
            loss_train = (per_node * weights).mean()
        else:
            loss_train = F.nll_loss(output[shuffled], labels[shuffled])
        loss_train.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            _, output = model(x=features, adj=adj)
            loss_val = F.nll_loss(output[idx_val], labels[idx_val]).item()
            acc_val = accuracy(output[idx_val], labels[idx_val]).item()
            if early_stopping is not None and early_stopping.check(
                [acc_val, loss_val], epoch
            ):
                break
            if args.log_every > 0 and epoch % args.log_every == 0:
                train_acc = accuracy(output[idx_train], labels[idx_train]).item()
                test_acc = accuracy(output[idx_test], labels[idx_test]).item()
                print(
                    f"Epoch {epoch}: train={train_acc:.4f}, val={acc_val:.4f}, "
                    f"test={test_acc:.4f}, elapsed={time.time() - start:.2f}s"
                )
                start = time.time()

    if early_stopping is not None:
        model.load_state_dict(early_stopping.best_state)
        selected_val = float(early_stopping.remembered_vals[0])
        print(f"Loading validation-best epoch {early_stopping.best_epoch}")
    else:
        selected_val = float(acc_val)
        print(f"Using final epoch {args.epochs - 1}")

    model.eval()
    with torch.no_grad():
        _, output = model(x=features, adj=adj)
        test_acc = accuracy(output[idx_test], labels[idx_test]).item()
    return float(test_acc), selected_val

def run_trial():
    data, meta = load_data(
        dset=args.dataset,
        normalize_features=args.normalize_features,
        data_source=args.data_source,
        deeprobust_setting=args.deeprobust_setting,
        split_seed=args.split_seed,
    )
    apply_attack_to_data(data, args)

    if args.raw_graph:
        features = data.x.detach().cpu()
        adj = raw_adjacency(data)
        args._node_loss_weights = None
    else:
        feature_path = artifact_path(args.dataset, "X_hybrid.pt")
        if not os.path.exists(feature_path):
            raise FileNotFoundError(
                f"Missing {feature_path}. Run module one for this setting first."
            )
        features = torch.load(feature_path, map_location="cpu")
        adj = prepare_defense_adjacency(data.num_nodes)

    if features.size(0) != data.num_nodes:
        raise ValueError(
            f"Feature rows {features.size(0)} do not match {data.num_nodes} graph nodes."
        )
    features = features.float().to(device)
    labels = data.y.to(device)
    idx_train = torch.where(data.train_mask)[0].to(device)
    idx_val = torch.where(data.val_mask)[0].to(device)
    idx_test = torch.where(data.test_mask)[0].to(device)

    trial_seed = int(torch.initial_seed() % (2**32))
    setup_seed(trial_seed)
    return fit_model(
        features,
        labels,
        adj,
        idx_train,
        idx_val,
        idx_test,
        meta["num_classes"],
    )

def hyperparameters():
    names = [
        "dataset",
        "attack",
        "ptb_rate",
        "attack_seed",
        "split_seed",
        "artifact_tag",
        "num_trials",
        "hidden",
        "num_layers",
        "dropout",
        "lr",
        "weight_decay",
        "epochs",
        "patience",
        "trust_gate_mode",
        "trust_node_threshold",
        "trust_loss_min_weight",
        "trust_loss_power",
        "anomaly_threshold",
        "edge_anomaly_weight",
        "edge_anomaly_top_ratio",
        "struct_score_threshold",
        "struct_score_ppr_weight",
        "struct_score_feat_weight",
        "beta_attr",
        "feature_topk",
    ]
    return {name: getattr(args, name) for name in names}

def save_summary(test_accs, val_accs):
    log_dir = log_dir_from_args(args, args.dataset.lower())
    os.makedirs(log_dir, exist_ok=True)
    prefix = "raw_graph" if args.raw_graph else "exriskgnn"
    path = os.path.join(log_dir, f"{prefix}_train_summary.json")
    payload = {
        "dataset": args.dataset.lower(),
        "hyperparameters": hyperparameters(),
        "trial_test_accuracy": test_accs,
        "average_accuracy_percent": float(np.mean(test_accs) * 100),
        "std_accuracy_percent": float(np.std(test_accs) * 100),
        "trial_val_accuracy": val_accs,
        "average_val_accuracy_percent": float(np.mean(val_accs) * 100),
        "std_val_accuracy_percent": float(np.std(val_accs) * 100),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path

def main():
    print(f"Dataset/attack: {args.dataset}/{attack_tag(args) or 'clean'}")
    test_accs = []
    val_accs = []
    for trial in range(1, args.num_trials + 1):
        setup_seed(trial)
        test_acc, val_acc = run_trial()
        test_accs.append(test_acc)
        val_accs.append(val_acc)
        print(f"Trial {trial}: val={val_acc:.4f}, test={test_acc:.4f}")

    mean = np.mean(test_accs) * 100
    std = np.std(test_accs) * 100
    print(f"[FINAL RESULT] Average Accuracy: {mean:.2f} ± {std:.2f}")
    print(f"Summary: {save_summary(test_accs, val_accs)}")

if __name__ == "__main__":
    main()
