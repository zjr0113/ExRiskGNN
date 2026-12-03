import importlib.util
import numpy as np
from pathlib import Path
import scipy.sparse as sp
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import types

def _load_deeprobust_global_attack_class(module_name, class_name):

    import deeprobust

    graph_attack_dir = Path(deeprobust.__file__).parent / "graph" / "global_attack"
    package_name = "deeprobust.graph.global_attack"

    package = types.ModuleType(package_name)
    package.__path__ = [str(graph_attack_dir)]
    sys.modules[package_name] = package

    base_spec = importlib.util.spec_from_file_location(
        f"{package_name}.base_attack",
        graph_attack_dir / "base_attack.py",
    )
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_spec.name] = base_module
    base_spec.loader.exec_module(base_module)
    package.BaseAttack = base_module.BaseAttack

    module_spec = importlib.util.spec_from_file_location(
        f"{package_name}.{module_name}",
        graph_attack_dir / f"{module_name}.py",
    )
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, class_name)

def _as_csr_features(features):
    if sp.issparse(features):
        return features.tocsr()
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    return sp.csr_matrix(np.asarray(features, dtype=np.float32))

def _modified_adj_to_scipy(modified_adj):
    if torch.is_tensor(modified_adj):
        if modified_adj.is_sparse:
            modified_adj = modified_adj.coalesce().cpu()
            rows = modified_adj.indices()[0].numpy()
            cols = modified_adj.indices()[1].numpy()
            vals = modified_adj.values().numpy()
            return sp.coo_matrix((vals, (rows, cols)), shape=tuple(modified_adj.shape)).tocsr()
        return sp.csr_matrix(modified_adj.detach().cpu().numpy())
    return modified_adj.tocsr()

def _as_numpy_labels(labels):
    if torch.is_tensor(labels):
        return labels.detach().cpu().numpy()
    return np.asarray(labels)

def _row_normalize_scipy_features(features):
    features = _as_csr_features(features).astype(np.float32).tocsr()
    row_sum = np.asarray(features.sum(axis=1)).reshape(-1)
    inv = np.zeros_like(row_sum, dtype=np.float32)
    nonzero = row_sum > 0
    inv[nonzero] = 1.0 / row_sum[nonzero]
    return sp.diags(inv).dot(features).tocsr()

def _resolve_torch_device(device):
    if device is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device

    device_name = str(device).strip().lower()
    if not device_name or device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return torch.device("cuda:0")
    return torch.device(device)

def _patch_deeprobust_normalize_adj_tensor():

    import deeprobust.graph.utils as dr_utils

    if getattr(dr_utils.normalize_adj_tensor, "_codex_sparse_aware", False):
        return

    original_normalize_adj_tensor = dr_utils.normalize_adj_tensor

    def normalize_adj_tensor_sparse_aware(adj, sparse=False):
        if sparse or (torch.is_tensor(adj) and adj.is_sparse):
            return original_normalize_adj_tensor(adj, sparse=True)
        return original_normalize_adj_tensor(adj, sparse=False)

    normalize_adj_tensor_sparse_aware._codex_sparse_aware = True
    dr_utils.normalize_adj_tensor = normalize_adj_tensor_sparse_aware

def run_dice(adj, labels, n_perturbations, seed=15):
    DICE = _load_deeprobust_global_attack_class("dice", "DICE")

    np.random.seed(seed)
    labels = _as_numpy_labels(labels)
    model = DICE()
    model.attack(adj.copy().tocsr(), labels, n_perturbations)
    return model.modified_adj.tocsr()

def run_pgd(
    adj,
    features,
    labels,
    idx_train,
    n_perturbations,
    idx_val=None,
    idx_test=None,
    seed=15,
    epochs=18,
    hidden=16,
    dropout=0.5,
    lr=0.01,
    weight_decay=5e-4,
    loss_type="CE",
    normalize_features=True,
    use_pseudo_labels=True,
    device=None,
):
    from deeprobust.graph.defense import GCN

    PGDAttack = _load_deeprobust_global_attack_class("topology_attack", "PGDAttack")

    if int(n_perturbations) <= 0:
        raise ValueError("PGDAttack requires n_perturbations > 0.")

    device = _resolve_torch_device(device)
    print(f">>> PGDAttack device: {device}")
    print(f">>> PGDAttack loss_type: {loss_type}")
    print(">>> PGDAttack mode: structure-only")
    print(">>> PGDAttack protocol: normalized features + node-aligned pseudo labels + train/test attack idx")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    adj_cpu = adj.copy().tocsr()
    features_cpu = _as_csr_features(features).copy().tocsr()
    if normalize_features:
        features_cpu = _row_normalize_scipy_features(features_cpu)
    labels_cpu = _as_numpy_labels(labels).astype(np.int64)
    idx_train = np.asarray(idx_train, dtype=np.int64)
    if idx_val is not None:
        idx_val = np.asarray(idx_val, dtype=np.int64)
    if idx_test is not None:
        idx_test = np.asarray(idx_test, dtype=np.int64)

    adj_dense = adj_cpu.toarray().astype(np.float32)
    features_dense = features_cpu.toarray().astype(np.float32)
    adj_t = torch.from_numpy(adj_dense).float().to(device)
    features_t = torch.from_numpy(features_dense).float().to(device)
    labels_t = torch.from_numpy(labels_cpu).long().to(device)

    target_gcn = GCN(
        nfeat=features_t.shape[1],
        nclass=int(labels_t.max().item()) + 1,
        nhid=hidden,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
    ).to(device)
    if idx_val is not None and len(idx_val) > 0:
        target_gcn.fit(features_t, adj_t, labels_t, idx_train, idx_val, patience=30, verbose=False)
    else:
        target_gcn.fit(features_t, adj_t, labels_t, idx_train, verbose=False)

    attack_labels = labels_t
    attack_idx = idx_train
    if use_pseudo_labels:
        target_gcn.eval()
        with torch.no_grad():
            fake_labels = target_gcn.predict(features_t, adj_t)
            fake_labels = torch.argmax(fake_labels, 1).detach().cpu()

        if idx_test is not None and len(idx_test) > 0:
            idx_fake = np.concatenate([idx_train, idx_test]).astype(np.int64)
        else:
            idx_others_for_attack = np.asarray(list(set(np.arange(len(labels_cpu))) - set(idx_train)), dtype=np.int64)
            idx_fake = np.concatenate([idx_train, idx_others_for_attack]).astype(np.int64)

        idx_train_t = torch.from_numpy(idx_train).long()
        attack_labels = fake_labels.clone().long()
        attack_labels[idx_train_t] = torch.from_numpy(labels_cpu[idx_train]).long()
        attack_labels = attack_labels.to(device)
        attack_idx = idx_fake

    model = PGDAttack(
        model=target_gcn,
        nnodes=adj_cpu.shape[0],
        loss_type=str(loss_type).upper(),
        attack_structure=True,
        attack_features=False,
        device=device,
    ).to(device)

    model.attack(
        features_dense,
        adj_dense,
        attack_labels.detach().cpu(),
        attack_idx,
        n_perturbations=int(n_perturbations),
        epochs=int(epochs),
    )
    modified_adj = _modified_adj_to_scipy(model.modified_adj)
    return modified_adj, None

class _AdaptivePGDGCN(nn.Module):

    def __init__(self, nfeat, nhid, nclass, dropout):
        super().__init__()
        self.fc1 = nn.Linear(int(nfeat), int(nhid))
        self.fc2 = nn.Linear(int(nhid), int(nclass))
        self.dropout = float(dropout)

    def forward(self, features, normalized_adj):
        hidden = normalized_adj @ self.fc1(features)
        hidden = F.relu(hidden)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        logits = normalized_adj @ self.fc2(hidden)
        return F.log_softmax(logits, dim=1)

def _dense_normalize_adj(adj):
    n = int(adj.shape[0])
    adj_with_self = adj + torch.eye(n, dtype=adj.dtype, device=adj.device)
    degree = adj_with_self.sum(dim=1).clamp_min(1e-12)
    inv_sqrt = degree.rsqrt()
    return inv_sqrt[:, None] * adj_with_self * inv_sqrt[None, :]

def _project_l1_box_(values, budget, bisection_steps=40):

    with torch.no_grad():
        values.clamp_(0.0, 1.0)
        if float(values.sum().item()) <= float(budget):
            return
        left = float((values - 1.0).min().item())
        right = float(values.max().item())
        for _ in range(int(bisection_steps)):
            mid = 0.5 * (left + right)
            projected_sum = torch.clamp(values - mid, min=0.0, max=1.0).sum()
            if float(projected_sum.item()) > float(budget):
                left = mid
            else:
                right = mid
        values.copy_(torch.clamp(values - right, min=0.0, max=1.0))

def _cw_attack_loss(log_probs, labels):
    rows = torch.arange(labels.numel(), device=labels.device)
    true_scores = log_probs[rows, labels]
    masked = log_probs.clone()
    masked[rows, labels] = -1e9
    other_scores = masked.max(dim=1).values
    return -(true_scores - other_scores).clamp_min(0.0).mean()

def run_adaptive_pgd(
    adj,
    features,
    labels,
    idx_train,
    n_perturbations,
    idx_val=None,
    idx_test=None,
    seed=15,
    epochs=80,
    hidden=16,
    dropout=0.5,
    lr=0.01,
    weight_decay=5e-4,
    loss_type="CW",
    device=None,
    init_adj=None,
    inner_steps=1,
    attack_step_size=0.25,
    struct_threshold=0.80,
    ppr_weight=0.70,
    feat_weight=0.30,
    edge_temperature=0.08,
    node_anomaly_threshold=0.65,
    node_temperature=0.10,
    trust_node_threshold=0.40,
    trust_loss_min_weight=0.30,
    trust_loss_power=2.0,
    risk_penalty=0.0,
    raw_objective_weight=0.0,
    candidate_mode="all",
    initialization_mode="random",
    target_scope="train_test",
    selection_mode="best",
    knowledge_mode="target_config",
):

    from deeprobust.graph.defense import GCN as DeepRobustGCN

    if int(n_perturbations) <= 0:
        raise ValueError("Adaptive PGD requires n_perturbations > 0.")

    device = _resolve_torch_device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    adj_cpu = adj.copy().tocsr()
    features_cpu = _row_normalize_scipy_features(_as_csr_features(features))
    labels_cpu = _as_numpy_labels(labels).astype(np.int64)
    idx_train = np.asarray(idx_train, dtype=np.int64)
    idx_val = None if idx_val is None else np.asarray(idx_val, dtype=np.int64)
    idx_test = None if idx_test is None else np.asarray(idx_test, dtype=np.int64)

    adj_t = torch.from_numpy(adj_cpu.toarray().astype(np.float32)).to(device)
    features_t = torch.from_numpy(features_cpu.toarray().astype(np.float32)).to(device)
    labels_t = torch.from_numpy(labels_cpu).long().to(device)
    n = int(adj_t.shape[0])

    pseudo_model = DeepRobustGCN(
        nfeat=features_t.shape[1],
        nclass=int(labels_t.max().item()) + 1,
        nhid=int(hidden),
        dropout=float(dropout),
        lr=float(lr),
        weight_decay=float(weight_decay),
        device=device,
    ).to(device)
    if idx_val is not None and len(idx_val) > 0:
        pseudo_model.fit(features_t, adj_t, labels_t, idx_train, idx_val, patience=30, verbose=False)
    else:
        pseudo_model.fit(features_t, adj_t, labels_t, idx_train, verbose=False)
    pseudo_model.eval()
    with torch.no_grad():
        pseudo_labels = pseudo_model.predict(features_t, adj_t).argmax(dim=1).long()
        pseudo_labels[torch.as_tensor(idx_train, device=device)] = labels_t[torch.as_tensor(idx_train, device=device)]

    target_scope = str(target_scope).lower()
    if target_scope == "nontrain":
        attack_idx_np = np.setdiff1d(
            np.arange(n, dtype=np.int64),
            idx_train,
            assume_unique=False,
        )
    elif target_scope == "train_test" and idx_test is not None and len(idx_test) > 0:
        attack_idx_np = np.concatenate([idx_train, idx_test]).astype(np.int64)
    elif target_scope == "train_test":
        attack_idx_np = np.arange(n, dtype=np.int64)
    else:
        raise ValueError(
            f"Unsupported adaptive PGD target scope: {target_scope}. "
            "Choose from: train_test, nontrain."
        )
    attack_idx = torch.as_tensor(attack_idx_np, dtype=torch.long, device=device)

    with torch.no_grad():
        degree = adj_t.sum(dim=1).clamp_min(1.0)
        clean_norm = degree.rsqrt()[:, None] * adj_t * degree.rsqrt()[None, :]
        topo_raw = clean_norm @ clean_norm
        observed = topo_raw[adj_t > 0]
        positive = observed[observed > 0]
        if positive.numel() > 0:
            topo_scale = torch.quantile(positive, 0.90).clamp_min(1e-6)
        else:
            topo_scale = topo_raw.max().clamp_min(1e-6)
        topo_support = (topo_raw / topo_scale).clamp(0.0, 1.0)

        x_norm = F.normalize(features_t, p=2, dim=1, eps=1e-12)
        feat_support = (x_norm @ x_norm.t()).clamp(0.0, 1.0)
        weight_sum = max(float(ppr_weight) + float(feat_weight), 1e-12)
        reliability = (
            float(ppr_weight) * topo_support + float(feat_weight) * feat_support
        ) / weight_sum
        reliability.fill_diagonal_(1.0)
        edge_risk = (1.0 - reliability).clamp(0.0, 1.0)
        keep_reliability = float(np.clip(1.0 - float(struct_threshold), 0.0, 1.0))
        keep_prob = torch.sigmoid(
            (reliability - keep_reliability) / max(float(edge_temperature), 1e-6)
        )
        keep_prob.fill_diagonal_(0.0)

    tril = torch.tril_indices(n, n, offset=-1, device=device)
    candidate_mode = str(candidate_mode).lower()
    if candidate_mode == "all":
        eligible_flips = torch.ones(tril.shape[1], dtype=torch.bool, device=device)
    elif candidate_mode == "bypass":
        eligible_flips = keep_prob[tril[0], tril[1]] >= 0.5
    else:
        raise ValueError(
            f"Unsupported adaptive PGD candidate mode: {candidate_mode}. "
            "Choose from: all, bypass."
        )
    eligible_count = int(eligible_flips.sum().item())
    if eligible_count < int(n_perturbations):
        raise RuntimeError(
            f"Defense-aware candidate pool is smaller than the attack budget: "
            f"eligible={eligible_count}, budget={n_perturbations}"
        )
    complementary = (1.0 - torch.eye(n, device=device) - adj_t) - adj_t
    changes = nn.Parameter(torch.zeros(tril.shape[1], device=device))

    initialization_mode = str(initialization_mode).lower()
    if initialization_mode == "zero":
        if init_adj is not None:
            raise ValueError("Zero initialization cannot be combined with init_adj.")
        with torch.no_grad():
            changes.zero_()
        init_mode = "zero"
    elif initialization_mode == "random" and init_adj is not None:
        init_csr = _modified_adj_to_scipy(init_adj)
        if init_csr.shape != adj_cpu.shape:
            raise ValueError(f"Adaptive PGD init adjacency shape {init_csr.shape} != {adj_cpu.shape}")
        init_t = torch.from_numpy(init_csr.toarray().astype(np.float32)).to(device)
        init_flips = (init_t != adj_t).float()
        with torch.no_grad():
            changes.copy_(0.95 * init_flips[tril[0], tril[1]] * eligible_flips.float())
            if float(changes.sum().item()) < 1.0:
                eligible_indices = torch.where(eligible_flips)[0]
                generator = torch.Generator(device=device)
                generator.manual_seed(int(seed) + 1009)
                selected = eligible_indices[
                    torch.randperm(eligible_indices.numel(), generator=generator, device=device)[
                        : int(n_perturbations)
                    ]
                ]
                changes.zero_()
                changes[selected] = 0.10
                init_mode = "eligible_random_after_incompatible_standard_pgd"
            else:
                init_mode = "standard_pgd_graph"
            _project_l1_box_(changes, int(n_perturbations))
    elif initialization_mode == "random":
        with torch.no_grad():
            eligible_indices = torch.where(eligible_flips)[0]
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed) + 1009)
            selected = eligible_indices[
                torch.randperm(eligible_indices.numel(), generator=generator, device=device)[
                    : int(n_perturbations)
                ]
            ]
            changes.zero_()
            changes[selected] = 0.10
            _project_l1_box_(changes, int(n_perturbations))
        init_mode = "eligible_random"
    else:
        raise ValueError(
            f"Unsupported adaptive PGD initialization mode: {initialization_mode}. "
            "Choose from: random, zero."
        )

    def modified_adj_from_changes():
        matrix = torch.zeros((n, n), dtype=adj_t.dtype, device=device)
        matrix[tril[0], tril[1]] = changes
        matrix = matrix + matrix.t()
        return adj_t + complementary * matrix, matrix

    def defense_proxy(modified_adj):
        defended = modified_adj * keep_prob
        normalized = _dense_normalize_adj(defended)
        residual = modified_adj * edge_risk
        degree_now = modified_adj.sum(dim=1).clamp_min(1e-12)
        node_anomaly = (residual.sum(dim=1) / degree_now).clamp(0.0, 1.0)
        node_trust = torch.sigmoid(
            (float(node_anomaly_threshold) - node_anomaly) / max(float(node_temperature), 1e-6)
        )
        raw_weight = float(trust_loss_min_weight) + (1.0 - float(trust_loss_min_weight)) * node_trust.pow(
            max(float(trust_loss_power), 1e-6)
        )
        normal_gate = torch.sigmoid(
            (node_trust - (1.0 - float(trust_node_threshold))) / max(float(node_temperature), 1e-6)
        )
        loss_weight = raw_weight * (1.0 - normal_gate) + normal_gate
        return normalized, node_anomaly, node_trust, loss_weight

    victim = _AdaptivePGDGCN(
        nfeat=features_t.shape[1],
        nhid=int(hidden),
        nclass=int(labels_t.max().item()) + 1,
        dropout=float(dropout),
    ).to(device)
    victim_optimizer = torch.optim.Adam(victim.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    raw_objective_weight = max(0.0, float(raw_objective_weight))
    raw_victim = None
    raw_victim_optimizer = None
    if raw_objective_weight > 0.0:
        raw_victim = _AdaptivePGDGCN(
            nfeat=features_t.shape[1],
            nhid=int(hidden),
            nclass=int(labels_t.max().item()) + 1,
            dropout=float(dropout),
        ).to(device)
        raw_victim_optimizer = torch.optim.Adam(
            raw_victim.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
    idx_train_t = torch.as_tensor(idx_train, dtype=torch.long, device=device)

    clean_norm_proxy, _, _, clean_loss_weight = defense_proxy(adj_t)
    clean_raw_norm = _dense_normalize_adj(adj_t).detach() if raw_victim is not None else None
    for _ in range(100):
        victim.train()
        output = victim(features_t, clean_norm_proxy.detach())
        per_node = F.nll_loss(output[idx_train_t], labels_t[idx_train_t], reduction="none")
        loss = (per_node * clean_loss_weight.detach()[idx_train_t]).sum() / clean_loss_weight.detach()[idx_train_t].sum().clamp_min(1e-12)
        victim_optimizer.zero_grad()
        loss.backward()
        victim_optimizer.step()
        if raw_victim is not None:
            raw_victim.train()
            raw_output = raw_victim(features_t, clean_raw_norm)
            raw_train_loss = F.nll_loss(raw_output[idx_train_t], labels_t[idx_train_t])
            raw_victim_optimizer.zero_grad()
            raw_train_loss.backward()
            raw_victim_optimizer.step()

    last_grad_norm = 0.0
    best_objective = -float("inf")
    best_epoch = -1
    best_changes = changes.detach().clone()
    for epoch in range(int(epochs)):
        modified_adj, change_matrix = modified_adj_from_changes()
        normalized, node_anomaly, _, loss_weight = defense_proxy(modified_adj)
        raw_normalized = _dense_normalize_adj(modified_adj) if raw_victim is not None else None

        for _ in range(max(1, int(inner_steps))):
            victim.train()
            output = victim(features_t, normalized.detach())
            per_node = F.nll_loss(output[idx_train_t], labels_t[idx_train_t], reduction="none")
            train_loss = (per_node * loss_weight.detach()[idx_train_t]).sum() / loss_weight.detach()[idx_train_t].sum().clamp_min(1e-12)
            victim_optimizer.zero_grad()
            train_loss.backward()
            victim_optimizer.step()
            if raw_victim is not None:
                raw_victim.train()
                raw_output = raw_victim(features_t, raw_normalized.detach())
                raw_train_loss = F.nll_loss(raw_output[idx_train_t], labels_t[idx_train_t])
                raw_victim_optimizer.zero_grad()
                raw_train_loss.backward()
                raw_victim_optimizer.step()

        victim.eval()
        for parameter in victim.parameters():
            parameter.requires_grad_(False)
        output = victim(features_t, normalized)
        if str(loss_type).upper() == "CE":
            classification_loss = F.nll_loss(output[attack_idx], pseudo_labels[attack_idx])
        else:
            classification_loss = _cw_attack_loss(output[attack_idx], pseudo_labels[attack_idx])
        raw_classification_loss = classification_loss.new_zeros(())
        if raw_victim is not None:
            raw_victim.eval()
            for parameter in raw_victim.parameters():
                parameter.requires_grad_(False)
            raw_output = raw_victim(features_t, raw_normalized)
            if str(loss_type).upper() == "CE":
                raw_classification_loss = F.nll_loss(
                    raw_output[attack_idx], pseudo_labels[attack_idx]
                )
            else:
                raw_classification_loss = _cw_attack_loss(
                    raw_output[attack_idx], pseudo_labels[attack_idx]
                )
        expected_flips = (change_matrix.sum() / 2.0).clamp_min(1.0)
        expected_risk = (change_matrix * edge_risk).sum() / (2.0 * expected_flips)
        objective = (
            classification_loss
            + raw_objective_weight * raw_classification_loss
            - float(risk_penalty) * expected_risk
        )
        gradient = torch.autograd.grad(objective, changes, retain_graph=False)[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f"Adaptive PGD produced a non-finite gradient at epoch {epoch}")
        last_grad_norm = float(gradient.norm().item())
        if last_grad_norm <= 0.0:
            raise RuntimeError(f"Adaptive PGD produced a zero gradient at epoch {epoch}")
        with torch.no_grad():
            current_objective = float(objective.item())
            if current_objective > best_objective:
                best_objective = current_objective
                best_epoch = int(epoch)
                best_changes.copy_(changes)
            scaled_gradient = gradient / gradient.abs().mean().clamp_min(1e-12)
            step = float(attack_step_size) / np.sqrt(float(epoch) + 1.0)
            changes.add_(step * scaled_gradient)
            changes.mul_(eligible_flips.float())
            _project_l1_box_(changes, int(n_perturbations))
        for parameter in victim.parameters():
            parameter.requires_grad_(True)
        if raw_victim is not None:
            for parameter in raw_victim.parameters():
                parameter.requires_grad_(True)

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == int(epochs):
            print(
                f">>> adaptive_pgd epoch={epoch + 1}/{int(epochs)} "
                f"objective={float(objective.item()):.6f} "
                f"classification={float(classification_loss.item()):.6f} "
                f"raw_classification={float(raw_classification_loss.item()):.6f} "
                f"expected_risk={float(expected_risk.item()):.6f} "
                f"grad_norm={last_grad_norm:.6f}",
                flush=True,
            )

    selection_mode = str(selection_mode).lower()
    if selection_mode not in {"best", "final"}:
        raise ValueError(
            f"Unsupported adaptive PGD selection mode: {selection_mode}. "
            "Choose from: best, final."
        )
    with torch.no_grad():
        if selection_mode == "best":
            changes.copy_(best_changes)

        eligible_scores = changes.masked_fill(~eligible_flips, float("-inf"))
        top_indices = torch.topk(eligible_scores, k=int(n_perturbations), largest=True).indices
        discrete = torch.zeros_like(changes)
        discrete[top_indices] = 1.0
        changes.copy_(discrete)
        modified_adj, change_matrix = modified_adj_from_changes()
        modified_adj = (modified_adj > 0.5).float()
        modified_adj.fill_diagonal_(0.0)
        modified_adj = torch.maximum(modified_adj, modified_adj.t())

        flip_mask = modified_adj != adj_t
        actual_flips = int(torch.tril(flip_mask, diagonal=-1).sum().item())
        if actual_flips != int(n_perturbations):
            raise RuntimeError(f"Adaptive PGD flip budget mismatch: expected {n_perturbations}, got {actual_flips}")
        flipped_reliability = reliability[torch.tril(flip_mask, diagonal=-1)]
        flipped_keep = keep_prob[torch.tril(flip_mask, diagonal=-1)]
        additions = int(torch.tril(flip_mask & (adj_t < 0.5), diagonal=-1).sum().item())
        deletions = actual_flips - additions

    knowledge_mode = str(knowledge_mode).lower()
    if knowledge_mode not in {"target_config", "graybox_fixed"}:
        raise ValueError(
            f"Unsupported adaptive PGD knowledge mode: {knowledge_mode}. "
            "Choose from: target_config, graybox_fixed."
        )
    info = {
        "protocol": (
            "one_step_gray_box_fixed_surrogate_adaptive_poisoning"
            if (
                int(epochs) == 1
                and init_mode == "zero"
                and target_scope == "nontrain"
                and selection_mode == "final"
                and knowledge_mode == "graybox_fixed"
            )
            else (
                "defense_aware_pgd_standard_e2e_proxy"
                if candidate_mode == "all"
                else "defense_aware_pgd_evasive_proxy"
            )
        ),
        "proxy": "edge_excluded_two_hop_plus_feature_soft_purification_and_node_trust",
        "candidate_mode": candidate_mode,
        "init_mode": init_mode,
        "target_scope": target_scope,
        "selection_mode": selection_mode,
        "knowledge_mode": knowledge_mode,
        "epochs": int(epochs),
        "inner_steps": int(inner_steps),
        "attack_step_size": float(attack_step_size),
        "loss_type": str(loss_type).upper(),
        "struct_threshold": float(struct_threshold),
        "ppr_weight": float(ppr_weight),
        "feat_weight": float(feat_weight),
        "edge_temperature": float(edge_temperature),
        "node_anomaly_threshold": float(node_anomaly_threshold),
        "node_temperature": float(node_temperature),
        "trust_node_threshold": float(trust_node_threshold),
        "trust_loss_min_weight": float(trust_loss_min_weight),
        "trust_loss_power": float(trust_loss_power),
        "risk_penalty": float(risk_penalty),
        "raw_objective_weight": float(raw_objective_weight),
        "last_gradient_norm": float(last_grad_norm),
        "best_continuous_objective": float(best_objective),
        "best_epoch": int(best_epoch),
        "eligible_candidate_flips": int(eligible_count),
        "actual_flips": int(actual_flips),
        "additions": int(additions),
        "deletions": int(deletions),
        "mean_flipped_proxy_reliability": float(flipped_reliability.mean().item()),
        "mean_flipped_soft_keep_probability": float(flipped_keep.mean().item()),
        "requires_exact_exriskgnn_final_evaluation": True,
    }
    return _modified_adj_to_scipy(modified_adj), None, info

def run_mettack(
    adj,
    features,
    labels,
    idx_train,
    idx_val,
    idx_unlabeled,
    n_perturbations,
    seed=15,
    epochs=400,
    hidden=16,
    dropout=0.5,
    lr=0.01,
    weight_decay=5e-4,
    patience=30,
    model_variant="Meta-Self",
    device=None,
):
    from deeprobust.graph.defense import GCN
    from deeprobust.graph.utils import preprocess

    MetaApprox = _load_deeprobust_global_attack_class("mettack", "MetaApprox")
    Metattack = _load_deeprobust_global_attack_class("mettack", "Metattack")
    _patch_deeprobust_normalize_adj_tensor()

    device = _resolve_torch_device(device)
    print(f">>> Metattack device: {device}")
    print(f">>> Metattack variant: {model_variant}")
    print(">>> Metattack mode: structure-only")
    print(">>> Metattack surrogate: Pro-GNN style (dropout=0.5, with_bias=True, train-only fit)")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    features = _as_csr_features(features)
    labels = _as_numpy_labels(labels)
    adj_cpu = adj.copy().tocsr()
    features_cpu = features.copy().tocsr()
    features_attack = features.copy().tocsr()
    adj_attack = adj_cpu
    labels_cpu = labels.copy()
    adj_t, features_t, labels_t = preprocess(adj_cpu, features_cpu, labels_cpu, preprocess_adj=False, device=device)

    surrogate = GCN(
        nfeat=features_t.shape[1],
        nclass=int(labels_t.max().item()) + 1,
        nhid=hidden,
        dropout=dropout,
        with_relu=False,
        with_bias=True,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
    ).to(device)
    surrogate.fit(
        features_t,
        adj_t,
        labels_t,
        np.asarray(idx_train, dtype=np.int64),
        train_iters=epochs,
        verbose=False,
    )
    del adj_t, features_t, labels_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if "Train" in model_variant:
        lambda_ = 1
    else:
        lambda_ = 0

    attack_cls = MetaApprox if model_variant.startswith("A-") else Metattack
    model = attack_cls(
        model=surrogate,
        nnodes=adj.shape[0],
        feature_shape=features.shape,
        attack_structure=True,
        attack_features=False,
        device=device,
        lambda_=lambda_,
    ).to(device)
    model.attack(
        features_attack,
        adj_attack,
        labels_cpu,
        idx_train,
        idx_unlabeled,
        n_perturbations,
        ll_constraint=False,
    )
    modified_adj = _modified_adj_to_scipy(model.modified_adj)
    return modified_adj, None

def run_random_attack(adj, n_perturbations, seed=15, attack_type="add"):
    Random = _load_deeprobust_global_attack_class("random_attack", "Random")

    np.random.seed(seed)
    model = Random()
    model.attack(adj.copy().tocsr(), n_perturbations=n_perturbations, type=attack_type)
    return model.modified_adj.tocsr()
