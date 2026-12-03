

import argparse
import json
import os

import numpy as np
import torch

from attack.utils import (
    apply_module2_dataset_attack_defaults,
    apply_module1_dataset_attack_defaults,
    apply_attack_to_data,
    artifact_prefix,
    module2_artifact_prefix,
)
from data_load import load_data

try:
    from utils import setup_seed
except ModuleNotFoundError:
    def setup_seed(seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

EPS = 1e-12

def preprocess_features_for_defense(features, args, label="features"):
    mode = str(getattr(args, "trust_feature_preprocess", "none")).lower()
    if mode in {"", "none"}:
        if torch.is_tensor(features):
            x = features.to_dense() if features.is_sparse else features
            return x.detach().cpu().numpy().astype(np.float32)
        return np.asarray(features, dtype=np.float32)
    x = torch.as_tensor(features).detach().clone().float()
    if x.is_sparse:
        x = x.to_dense()
    if mode == "clip01":
        x = x.clamp(0.0, 1.0)
    elif mode == "clip01_row_l1":
        x = x.clamp(0.0, 1.0)
        x = x / x.sum(dim=1, keepdim=True).clamp_min(1e-12)
    elif mode == "row_l1_abs":
        x = x / x.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
    elif mode == "row_l2":
        x = x / x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    else:
        raise ValueError(f"Unsupported trust_feature_preprocess={mode!r}")
    row_l2 = x.norm(p=2, dim=1)
    print(
        f">>> Feature preprocess ({label}): mode={mode}, min={x.min().item():.4f}, "
        f"max={x.max().item():.4f}, row_l2_mean={row_l2.mean().item():.4f}",
        flush=True,
    )
    return x.cpu().numpy().astype(np.float32)

def artifact_paths(args):
    dataset = args.dataset.lower()
    output_dir = os.path.join("gw2", dataset)
    module1_prefix = artifact_prefix(args)
    module1_legacy_prefix = artifact_prefix(args, include_extended=False)
    module2_prefix = module2_artifact_prefix(args)

    prefix = os.path.join(output_dir, module1_prefix)
    legacy_prefix = os.path.join(output_dir, module1_legacy_prefix)
    legacy_root_prefix = os.path.join("gw2", f"{dataset}_{module1_legacy_prefix}")
    module2_path_prefix = os.path.join(output_dir, module2_prefix)
    return {
        "A_hybrid": f"{prefix}_A_hybrid.pt",
        "X_hybrid": f"{prefix}_X_hybrid.pt",
        "feat_ppr_mu": f"{prefix}_feat_ppr_mu.pt",
        "feat_ppr_sig": f"{prefix}_feat_ppr_sig.pt",
        "node_ppr_mu": f"{prefix}_node_ppr_mu.pt",
        "node_ppr_sig": f"{prefix}_node_ppr_sig.pt",
        "X_refined": f"{module2_path_prefix}_X_refined.pt",
        "anomaly_score": f"{module2_path_prefix}_anomaly_score.pt",
        "abnormal_nodes": f"{module2_path_prefix}_abnormal_nodes.pt",
        "abnormal_mask": f"{module2_path_prefix}_abnormal_mask.pt",
        "node_trust_score": f"{module2_path_prefix}_node_trust_score.pt",
        "trust_score": f"{module2_path_prefix}_trust_score.pt",
        "config": f"{module2_path_prefix}_module2_config.json",
        "output_dir": output_dir,
        "legacy": {
            "A_hybrid_current": f"{legacy_prefix}_A_hybrid.pt",
            "X_hybrid_current": f"{legacy_prefix}_X_hybrid.pt",
            "feat_ppr_mu_current": f"{legacy_prefix}_feat_ppr_mu.pt",
            "feat_ppr_sig_current": f"{legacy_prefix}_feat_ppr_sig.pt",
            "node_ppr_mu_current": f"{legacy_prefix}_node_ppr_mu.pt",
            "node_ppr_sig_current": f"{legacy_prefix}_node_ppr_sig.pt",
            "A_hybrid": f"{legacy_root_prefix}_A_hybrid.pt",
            "X_hybrid": f"{legacy_root_prefix}_X_hybrid.pt",
            "feat_ppr_mu": f"{legacy_root_prefix}_feat_ppr_mu.pt",
            "feat_ppr_sig": f"{legacy_root_prefix}_feat_ppr_sig.pt",
            "node_ppr_mu": f"{legacy_root_prefix}_node_ppr_mu.pt",
            "node_ppr_sig": f"{legacy_root_prefix}_node_ppr_sig.pt",
        },
    }

def input_path(paths, key):
    path = paths[key]
    if os.path.exists(path):
        return path
    legacy = paths.get("legacy", {})
    current_key = f"{key}_current"
    if current_key in legacy and os.path.exists(legacy[current_key]):
        return legacy[current_key]
    return legacy.get(key, path)

def sparse_edge_pairs_from_tensor(tensor):
    if tensor.is_sparse:
        tensor = tensor.coalesce()
        idx = tensor.indices().detach().cpu().numpy()
        return [(int(u), int(v)) for u, v in zip(idx[0], idx[1]) if int(u) != int(v)]
    arr = tensor.detach().cpu().numpy()
    rows, cols = np.nonzero(arr > 0)
    return [(int(u), int(v)) for u, v in zip(rows, cols) if int(u) != int(v)]

def build_attr_scores(feat_ppr_mu, num_nodes):
    raw_scores = []
    scored_counts = np.zeros(num_nodes, dtype=np.int64)
    for node_id in range(num_nodes):
        feat_mu_dict = feat_ppr_mu[node_id] if node_id < len(feat_ppr_mu) else {}
        node_raw = {}
        for feat_id, mu in feat_mu_dict.items():
            mu = float(mu)
            if np.isfinite(mu):
                node_raw[int(feat_id)] = mu
        raw_scores.append(node_raw)
        scored_counts[node_id] = len(node_raw)
    return raw_scores, scored_counts

def feature_presence_sets(features):
    features = np.asarray(features)
    present = []
    for node_id in range(features.shape[0]):
        present.append(set(np.flatnonzero(features[node_id] > 0).astype(np.int64).tolist()))
    return present

def global_percentile_attr_scores(raw_scores):
    items = []
    values = []
    for node_id, node_scores in enumerate(raw_scores):
        for feat_id, score in node_scores.items():
            items.append((node_id, feat_id))
            values.append(float(score))

    percentile_scores = [dict() for _ in raw_scores]
    if not values:
        return percentile_scores
    if len(values) == 1:
        node_id, feat_id = items[0]
        percentile_scores[node_id][feat_id] = 1.0
        return percentile_scores

    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, values.size)
    for (node_id, feat_id), rank in zip(items, ranks.tolist()):
        percentile_scores[node_id][feat_id] = float(rank)
    return percentile_scores

def bottom_mean(values, ratio):
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return None
    ratio = float(np.clip(ratio, 0.0, 1.0))
    k = min(vals.size, max(1, int(np.ceil(ratio * vals.size))))
    bottomk = np.partition(vals, k - 1)[:k]
    return float(np.mean(bottomk))

def expected_missing_anomaly(expected_items, present_features, expected_percentile):
    if not expected_items:
        return 0.0, 0
    threshold = float(np.clip(expected_percentile, 0.0, 1.0))
    denom = max(1e-12, 1.0 - threshold)
    total_weight = 0.0
    missing_weight = 0.0
    missing_count = 0
    for feat_id, score in expected_items:
        weight = max(0.0, (float(score) - threshold) / denom)
        total_weight += weight
        if int(feat_id) not in present_features:
            missing_weight += weight
            missing_count += 1
    if total_weight <= 1e-12:
        return 0.0, missing_count
    return float(np.clip(missing_weight / total_weight, 0.0, 1.0)), missing_count

def compute_attr_trust(
    percentile_scores,
    present_features,
    attr_bottomk_ratio,
    attr_expected_topk,
    attr_expected_percentile,
    attr_missing_weight,
):
    num_nodes = len(percentile_scores)
    attr_trust = np.ones(num_nodes, dtype=np.float32)
    attr_present_trust = np.ones(num_nodes, dtype=np.float32)
    attr_missing_anomaly = np.zeros(num_nodes, dtype=np.float32)
    attr_valid = np.zeros(num_nodes, dtype=bool)
    present_counts = np.zeros(num_nodes, dtype=np.int64)
    expected_counts = np.zeros(num_nodes, dtype=np.int64)
    missing_expected_counts = np.zeros(num_nodes, dtype=np.int64)
    topk = max(0, int(attr_expected_topk))
    expected_percentile = float(np.clip(attr_expected_percentile, 0.0, 1.0))
    missing_weight = float(np.clip(attr_missing_weight, 0.0, 1.0))

    for node_id, node_scores in enumerate(percentile_scores):
        present = present_features[node_id] if node_id < len(present_features) else set()
        present_values = [node_scores[feat_id] for feat_id in present if feat_id in node_scores]
        present_counts[node_id] = len(present_values)
        present_mean = bottom_mean(present_values, attr_bottomk_ratio)
        if present_mean is not None:
            attr_valid[node_id] = True
            attr_present_trust[node_id] = float(np.clip(present_mean, 0.0, 1.0))

        expected_items = [
            (feat_id, score)
            for feat_id, score in node_scores.items()
            if float(score) >= expected_percentile
        ]
        if topk > 0 and len(expected_items) > topk:
            expected_items = sorted(expected_items, key=lambda item: item[1], reverse=True)[:topk]
        expected_counts[node_id] = len(expected_items)
        missing_ratio, missing_count = expected_missing_anomaly(
            expected_items=expected_items,
            present_features=present,
            expected_percentile=expected_percentile,
        )
        if expected_items:
            attr_valid[node_id] = True
        missing_expected_counts[node_id] = missing_count
        attr_missing_anomaly[node_id] = float(np.clip(missing_weight * missing_ratio, 0.0, 1.0))
        attr_trust[node_id] = float(
            np.clip(attr_present_trust[node_id] * (1.0 - attr_missing_anomaly[node_id]), 0.0, 1.0)
        )

    attr_stats = {
        "attr_present_trust": attr_present_trust,
        "attr_missing_anomaly": attr_missing_anomaly,
        "present_attr_counts": present_counts,
        "expected_attr_counts": expected_counts,
        "missing_expected_attr_counts": missing_expected_counts,
    }
    return attr_trust, attr_valid, attr_stats

def adjacency_to_neighbor_sets(adj, num_nodes=None):
    if torch.is_tensor(adj):
        n = int(adj.size(0) if num_nodes is None else num_nodes)
        neighbors = [set() for _ in range(n)]
        for u, v in sparse_edge_pairs_from_tensor(adj):
            if 0 <= u < n and 0 <= v < n:
                neighbors[u].add(v)
        return neighbors
    adj = np.asarray(adj > 0, dtype=np.bool_)
    np.fill_diagonal(adj, False)
    return [set(np.flatnonzero(adj[i]).tolist()) for i in range(adj.shape[0])]

def jaccard_similarity(neighbors, i, j):
    ni = neighbors[i]
    nj = neighbors[j]
    union_size = len(ni | nj)
    if union_size == 0:
        return 1.0
    return float(len(ni & nj) / union_size)

def degree_bucket(degree):
    degree = int(degree)
    if degree <= 0:
        return 0
    if degree == 1:
        return 1
    if degree == 2:
        return 2
    if degree <= 4:
        return 3
    if degree <= 8:
        return 4
    if degree <= 16:
        return 5
    if degree <= 32:
        return 6
    return 7

def percentile_rank_by_group(values, groups, valid):
    ranks = np.ones(values.shape[0], dtype=np.float32)
    for group_id in np.unique(groups[valid]):
        idx = np.nonzero((groups == group_id) & valid)[0]
        if idx.size <= 1:
            ranks[idx] = 1.0
            continue
        vals = values[idx]
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]
        group_ranks = np.empty(idx.size, dtype=np.float32)
        start = 0
        while start < idx.size:
            end = start + 1
            while end < idx.size and sorted_vals[end] == sorted_vals[start]:
                end += 1
            if idx.size == 1:
                rank_value = 1.0
            else:
                rank_value = ((start + end - 1) / 2.0) / (idx.size - 1)
            group_ranks[order[start:end]] = rank_value
            start = end
        ranks[idx] = group_ranks
    return ranks

def compute_feature_homophily(neighbors, features):

    num_nodes = features.shape[0]
    feat_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + EPS)
    homophily = np.ones(num_nodes, dtype=np.float32)
    for node_id, node_neighbors in enumerate(neighbors):
        if not node_neighbors:
            continue
        neigh_list = list(node_neighbors)
        sims = feat_norm[node_id] @ feat_norm[neigh_list].T
        homophily[node_id] = float(np.mean(sims))
    return np.clip(homophily, 0.0, 1.0).astype(np.float32)

def compute_degree_deviation(neighbors):

    num_nodes = len(neighbors)
    degrees = np.asarray([len(n) for n in neighbors], dtype=np.float64)
    buckets = np.asarray([degree_bucket(int(d)) for d in degrees], dtype=np.int64)
    deviation = np.zeros(num_nodes, dtype=np.float32)
    for bucket_id in np.unique(buckets):
        idx = np.nonzero(buckets == bucket_id)[0]
        if idx.size <= 1:
            continue
        bucket_degrees = degrees[idx]
        med = np.median(bucket_degrees)
        mad = np.median(np.abs(bucket_degrees - med))
        if mad < EPS:
            mad = np.std(bucket_degrees) + EPS
        deviation[idx] = np.clip(np.abs(bucket_degrees - med) / (mad + EPS), 0.0, 5.0).astype(np.float32)

    if deviation.max() > EPS:
        deviation = deviation / (deviation.max() + EPS)
    return deviation.astype(np.float32)

def compute_struct_trust(neighbors, features, struct_bottomk_ratio, struct_min_degree,
                         feat_homophily_weight=0.3, degree_dev_weight=0.2):

    num_nodes = len(neighbors)
    struct_trust = np.ones(num_nodes, dtype=np.float32)
    struct_raw_trust = np.ones(num_nodes, dtype=np.float32)
    struct_rank_trust = np.ones(num_nodes, dtype=np.float32)
    struct_reliability = np.zeros(num_nodes, dtype=np.float32)
    struct_valid = np.zeros(num_nodes, dtype=bool)
    degrees = np.asarray([len(node_neighbors) for node_neighbors in neighbors], dtype=np.int64)
    degree_buckets = np.asarray([degree_bucket(degree) for degree in degrees], dtype=np.int64)
    min_degree = max(1.0, float(struct_min_degree))

    feat_homophily = compute_feature_homophily(neighbors, features)
    degree_dev = compute_degree_deviation(neighbors)

    jaccard_weight = max(0.0, 1.0 - feat_homophily_weight - degree_dev_weight)

    for node_id, node_neighbors in enumerate(neighbors):
        degree = len(node_neighbors)
        if degree == 0:
            continue
        sims = [jaccard_similarity(neighbors, node_id, neigh) for neigh in node_neighbors]
        mean_sim = bottom_mean(sims, struct_bottomk_ratio)
        if mean_sim is None:
            continue
        reliability = min(1.0, float(degree) / min_degree)
        raw_trust = float(np.clip(mean_sim, 0.0, 1.0))
        struct_valid[node_id] = True
        struct_raw_trust[node_id] = raw_trust
        struct_reliability[node_id] = reliability

    struct_rank_trust = percentile_rank_by_group(
        values=struct_raw_trust,
        groups=degree_buckets,
        valid=struct_valid,
    )

    for node_id in range(num_nodes):
        if not struct_valid[node_id]:
            continue
        reliability = float(struct_reliability[node_id])
        rank_trust = float(np.clip(struct_rank_trust[node_id], 0.0, 1.0))
        fh = float(feat_homophily[node_id])
        dd = float(1.0 - degree_dev[node_id])

        combined_trust = jaccard_weight * rank_trust + feat_homophily_weight * fh + degree_dev_weight * dd
        struct_trust[node_id] = float(1.0 - reliability * (1.0 - combined_trust))

    struct_stats = {
        "struct_rank_trust": struct_rank_trust,
        "degrees": degrees,
        "degree_buckets": degree_buckets,
        "feat_homophily": feat_homophily,
        "degree_deviation": degree_dev,
    }
    return struct_trust, struct_raw_trust, struct_reliability, struct_valid, struct_stats

def top_mean(values, ratio):
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return 0.0
    ratio = float(np.clip(ratio, 0.0, 1.0))
    k = min(vals.size, max(1, int(np.ceil(ratio * vals.size))))
    return float(np.partition(vals, vals.size - k)[vals.size - k:].mean())

def build_incident_edge_anomaly(paths, refined_adj, num_nodes, top_ratio):
    edge_score_path = f"{os.path.join(paths['output_dir'], os.path.basename(paths['A_hybrid']).replace('_A_hybrid.pt', '_edge_scores.pt'))}"
    if not os.path.exists(edge_score_path):
        edge_score_path = os.path.join(
            paths["output_dir"],
            os.path.basename(input_path(paths, "A_hybrid")).replace("_A_hybrid.pt", "_edge_scores.pt"),
        )
    if not os.path.exists(edge_score_path):
        return np.zeros(num_nodes, dtype=np.float32), {
            "edge_score_path": edge_score_path,
            "edge_score_found": False,
            "remaining_scored_edges": 0,
            "nodes_with_incident_edge_scores": 0,
        }

    records = torch.load(edge_score_path, map_location="cpu")
    if torch.is_tensor(refined_adj):
        remaining_edges = {
            (min(u, v), max(u, v))
            for u, v in sparse_edge_pairs_from_tensor(refined_adj)
            if 0 <= u < num_nodes and 0 <= v < num_nodes
        }
    else:
        remaining = np.asarray(refined_adj > 0, dtype=np.bool_)
        np.fill_diagonal(remaining, False)
        remaining_edges = None
    incident_scores = [[] for _ in range(num_nodes)]
    remaining_scored_edges = 0

    for record in records:
        if "edge" not in record:
            continue
        u, v = record["edge"]
        u = int(u)
        v = int(v)
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
            continue
        if remaining_edges is not None:
            edge_key = (min(u, v), max(u, v))
            if edge_key not in remaining_edges:
                continue
        elif not remaining[u, v] and not remaining[v, u]:
            continue
        score = float(record.get("anomaly_score", 0.0))
        if not np.isfinite(score):
            continue
        score = float(np.clip(score, 0.0, 1.0))
        incident_scores[u].append(score)
        incident_scores[v].append(score)
        remaining_scored_edges += 1

    edge_anomaly = np.asarray(
        [top_mean(scores, top_ratio) for scores in incident_scores],
        dtype=np.float32,
    )
    stats = {
        "edge_score_path": edge_score_path,
        "edge_score_found": True,
        "remaining_scored_edges": int(remaining_scored_edges),
        "nodes_with_incident_edge_scores": int(sum(1 for scores in incident_scores if scores)),
        "edge_anomaly_mean": float(np.mean(edge_anomaly)) if edge_anomaly.size else 0.0,
        "edge_anomaly_max": float(np.max(edge_anomaly)) if edge_anomaly.size else 0.0,
    }
    return edge_anomaly, stats

def adaptive_threshold(anomaly_scores, k=2.0, min_threshold=0.3, max_threshold=0.9):

    scores = np.asarray(anomaly_scores, dtype=np.float64)
    if scores.size == 0:
        return 0.5
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    if mad < EPS:
        mad = float(np.std(scores))
    threshold = med + k * mad
    return float(np.clip(threshold, min_threshold, max_threshold))

def sigmoid_trust(anomaly_scores, threshold, temperature=0.10):

    scores = np.asarray(anomaly_scores, dtype=np.float64)
    x = (threshold - scores) / max(temperature, EPS)
    x = np.clip(x, -20.0, 20.0)
    trust = 1.0 / (1.0 + np.exp(-x))
    return trust.astype(np.float32)

def propagate_trust(trust_init, neighbors, alpha=0.3, safe_tau=0.6, num_iters=2):

    trust = trust_init.copy().astype(np.float64)
    num_nodes = len(neighbors)
    for _ in range(num_iters):
        trust_new = trust.copy()
        for node_id in range(num_nodes):
            node_neighbors = neighbors[node_id]
            if not node_neighbors:
                continue
            safe_neighbors = [n for n in node_neighbors if trust[n] >= safe_tau]
            if not safe_neighbors:
                continue
            neighbor_trust_mean = float(np.mean([trust[n] for n in safe_neighbors]))
            trust_new[node_id] = (1.0 - alpha) * trust[node_id] + alpha * neighbor_trust_mean
        trust = np.clip(trust_new, 0.0, 1.0)
    return trust.astype(np.float32)

def select_abnormal_nodes(scores, threshold):
    threshold = float(np.clip(threshold, 0.0, 1.0))
    abnormal_mask = scores >= threshold
    abnormal_idx = np.nonzero(abnormal_mask)[0].astype(np.int64)
    if abnormal_idx.size > 0:
        abnormal_idx = abnormal_idx[np.argsort(scores[abnormal_idx])[::-1]]
    return abnormal_mask, abnormal_idx

def save_outputs(
    paths, features, anomaly_score, abnormal_idx, abnormal_mask, node_trust, config,
    diagnostic_scores=None,
):
    os.makedirs(paths["output_dir"], exist_ok=True)
    torch.save(torch.from_numpy(features).float(), paths["X_refined"])
    torch.save(torch.from_numpy(anomaly_score).float(), paths["anomaly_score"])
    torch.save(torch.from_numpy(abnormal_idx).long(), paths["abnormal_nodes"])
    torch.save(torch.from_numpy(abnormal_mask.astype(np.bool_)), paths["abnormal_mask"])
    try:
        torch.save(torch.from_numpy(node_trust).float(), paths["node_trust_score"])
    except RuntimeError as exc:
        print(f"Warning: failed to save node_trust_score: {exc}", flush=True)
    torch.save(torch.from_numpy(node_trust).float(), paths["trust_score"])
    if diagnostic_scores:
        score_stem = paths["anomaly_score"].removesuffix("_anomaly_score.pt")
        for name, values in diagnostic_scores.items():
            torch.save(
                torch.from_numpy(np.asarray(values, dtype=np.float32)),
                f"{score_stem}_{name}.pt",
            )
    with open(paths["config"], "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

def parse_args():
    parser = argparse.ArgumentParser(description="ExRiskGNN stage-two residual edge-risk to node-risk propagation")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--data_source", type=str, default="deeprobust", choices=["deeprobust"])
    parser.add_argument("--deeprobust_setting", type=str, default="nettack", choices=["nettack"])
    parser.add_argument("--split_seed", type=int, default=15)
    parser.add_argument("--artifact_tag", type=str, default="")
    parser.add_argument("--attack", type=str, default="none",
                        choices=["none", "adaptive_pgd", "dice", "mettack", "pgd", "random", "nipa"])
    parser.add_argument("--ptb_rate", type=float, default=0.0)
    parser.add_argument("--attack_seed", type=int, default=15)
    parser.add_argument("--attack_dir", type=str, default="attacks")
    parser.add_argument("--attack_adj_path", type=str, default="")
    parser.add_argument("--attack_feat_path", type=str, default="")
    parser.add_argument("--attack_label_path", type=str, default="")
    parser.add_argument("--attack_train_mask_path", type=str, default="")
    parser.add_argument("--attack_val_mask_path", type=str, default="")
    parser.add_argument("--attack_test_mask_path", type=str, default="")
    parser.add_argument("--trust_feature_preprocess", type=str, default="none",
                        choices=["none", "row_l2", "row_l1_abs", "clip01", "clip01_row_l1"],
                        help="Optional defense-time feature stabilization applied before module-two scoring.")
    parser.add_argument("--del_ratio_struct", type=float, default=0.10)
    parser.add_argument("--del_ratio_attr", type=float, default=0.2)
    parser.add_argument("--attr_gamma", type=float, default=0.7)
    parser.add_argument("--augment_hops", type=int, default=2)
    parser.add_argument("--augment_alpha", type=float, default=0.5)
    parser.add_argument("--risk_lambda", type=float, default=0.70)
    parser.add_argument("--beta_attr", type=float, default=0.20)
    parser.add_argument("--feature_topk", type=int, default=128)
    parser.add_argument("--struct_nn_weight_mode", type=str, default="sqrtdeg", choices=["uniform", "sqrtdeg"])
    parser.add_argument("--struct_prune_mode", type=str, default="threshold", choices=["ratio", "threshold", "soft_threshold"])
    parser.add_argument("--struct_decision_mode", type=str, default="fused",
                        choices=["fused", "ppr_feat_guard", "local_adaptive"])
    parser.add_argument("--struct_score_threshold", type=float, default=0.865)
    parser.add_argument("--struct_feat_threshold", type=float, default=0.35)
    parser.add_argument("--struct_score_ppr_weight", type=float, default=0.70)
    parser.add_argument("--struct_score_feat_weight", type=float, default=0.30)
    parser.add_argument("--struct_ppr_direct_correction", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--struct_ppr_direct_scale", type=float, default=1.0)
    parser.add_argument("--struct_soft_delete_threshold", type=float, default=0.94)
    parser.add_argument("--struct_soft_min_weight", type=float, default=0.25)
    parser.add_argument("--struct_soft_power", type=float, default=1.0)
    parser.add_argument("--struct_ppr_edge_exclusion", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--attr_bottomk_ratio", type=float, default=0.2)
    parser.add_argument("--attr_expected_topk", type=int, default=128)
    parser.add_argument("--attr_expected_percentile", type=float, default=0.70)
    parser.add_argument("--attr_missing_weight", type=float, default=0.0)

    parser.add_argument("--struct_bottomk_ratio", type=float, default=0.1)
    parser.add_argument("--struct_min_degree", type=float, default=2.0)
    parser.add_argument("--struct_feat_homophily_weight", type=float, default=0.3)
    parser.add_argument("--struct_degree_dev_weight", type=float, default=0.2)

    parser.add_argument("--attr_anomaly_weight", type=float, default=-1.0)
    parser.add_argument("--struct_anomaly_weight", type=float, default=-1.0)
    parser.add_argument("--edge_anomaly_weight", type=float, default=0.50)
    parser.add_argument("--edge_anomaly_top_ratio", type=float, default=0.10)

    parser.add_argument("--anomaly_threshold", type=float, default=0.70)
    parser.add_argument("--adaptive_threshold_k", type=float, default=2.0,
                        help="MAD multiplier for adaptive threshold. Set 0 to use fixed threshold.")
    parser.add_argument("--adaptive_threshold_min", type=float, default=0.3)
    parser.add_argument("--adaptive_threshold_max", type=float, default=0.9)

    parser.add_argument("--trust_temperature", type=float, default=0.10,
                        help="Temperature for sigmoid trust mapping. Lower = sharper transition.")

    parser.add_argument("--trust_propagation_alpha", type=float, default=0.3,
                        help="Smoothing coefficient for trust propagation.")
    parser.add_argument("--trust_propagation_safe_tau", type=float, default=0.6,
                        help="Only neighbors with trust >= this are used for propagation.")
    parser.add_argument("--trust_propagation_iters", type=int, default=2,
                        help="Number of trust propagation iterations.")

    parser.add_argument("--trust_min_weight", type=float, default=0.2)
    parser.add_argument("--trust_power", type=float, default=1.0)
    parser.add_argument("--trust_msg_temperature", type=float, default=1.0)
    parser.add_argument("--trust_msg_min_weight", type=float, default=0.2)
    return parser.parse_args()

def main():
    args = parse_args()
    args = apply_module1_dataset_attack_defaults(args)
    args = apply_module2_dataset_attack_defaults(args)
    setup_seed(args.split_seed)

    paths = artifact_paths(args)
    missing = [
        input_path(paths, key)
        for key in {"A_hybrid", "X_hybrid", "feat_ppr_mu"}
        if not os.path.exists(input_path(paths, key))
    ]
    if missing:
        raise FileNotFoundError(
            "Missing module-one artifacts. Run python -m module1.hetero_ppr_refine first. Missing: "
            + ", ".join(missing)
        )

    data, _ = load_data(
        dset=args.dataset.lower(),
        normalize_features=0,
        data_source=args.data_source,
        deeprobust_setting=args.deeprobust_setting,
        split_seed=args.split_seed,
    )
    apply_attack_to_data(data, args)

    features = torch.load(input_path(paths, "X_hybrid"), map_location="cpu")
    a_hybrid = torch.load(input_path(paths, "A_hybrid"), map_location="cpu")
    feat_ppr_mu = torch.load(input_path(paths, "feat_ppr_mu"), map_location="cpu")

    if not torch.is_tensor(features):
        features = torch.as_tensor(features)
    if features.is_sparse:
        features = features.to_dense()
    features_np = preprocess_features_for_defense(features, args, label="module2")

    refined_adj = a_hybrid
    neighbors = adjacency_to_neighbor_sets(refined_adj, num_nodes=data.num_nodes)

    raw_attr_scores, scored_counts = build_attr_scores(
        feat_ppr_mu=feat_ppr_mu,
        num_nodes=data.num_nodes,
    )
    present_features = feature_presence_sets(features_np)
    percentile_attr_scores = global_percentile_attr_scores(raw_attr_scores)
    attr_trust, attr_valid, attr_stats = compute_attr_trust(
        percentile_scores=percentile_attr_scores,
        present_features=present_features,
        attr_bottomk_ratio=args.attr_bottomk_ratio,
        attr_expected_topk=args.attr_expected_topk,
        attr_expected_percentile=args.attr_expected_percentile,
        attr_missing_weight=args.attr_missing_weight,
    )

    struct_trust, struct_raw_trust, struct_reliability, struct_valid, struct_stats = compute_struct_trust(
        neighbors=neighbors,
        features=features_np,
        struct_bottomk_ratio=args.struct_bottomk_ratio,
        struct_min_degree=args.struct_min_degree,
        feat_homophily_weight=args.struct_feat_homophily_weight,
        degree_dev_weight=args.struct_degree_dev_weight,
    )

    attr_anomaly = 1.0 - attr_trust
    struct_anomaly = 1.0 - struct_trust
    self_anomaly = np.clip(1.0 - (attr_trust * struct_trust), 0.0, 1.0).astype(np.float32)
    edge_anomaly, edge_stats = build_incident_edge_anomaly(
        paths=paths,
        refined_adj=refined_adj,
        num_nodes=data.num_nodes,
        top_ratio=args.edge_anomaly_top_ratio,
    )

    attr_weight = float(getattr(args, "attr_anomaly_weight", -1.0))
    struct_weight = float(getattr(args, "struct_anomaly_weight", -1.0))
    edge_weight = float(np.clip(args.edge_anomaly_weight, 0.0, 1.0))
    explicit_weighted = attr_weight >= 0.0 or struct_weight >= 0.0
    if explicit_weighted:
        attr_weight = max(0.0, attr_weight)
        struct_weight = max(0.0, struct_weight)
        total_weight = max(EPS, attr_weight + struct_weight + edge_weight)
        attr_weight /= total_weight
        struct_weight /= total_weight
        edge_weight /= total_weight
        anomaly_score = np.clip(
            attr_weight * attr_anomaly + struct_weight * struct_anomaly + edge_weight * edge_anomaly,
            0.0, 1.0,
        ).astype(np.float32)
        fusion_method = "weighted_attr_struct_edge"
    else:
        anomaly_score = np.clip(
            (1.0 - edge_weight) * self_anomaly + edge_weight * edge_anomaly,
            0.0, 1.0,
        ).astype(np.float32)
        fusion_method = "legacy_self_edge"

    adaptive_k = float(args.adaptive_threshold_k)
    if adaptive_k > 0.0:
        threshold = adaptive_threshold(
            anomaly_score,
            k=adaptive_k,
            min_threshold=args.adaptive_threshold_min,
            max_threshold=args.adaptive_threshold_max,
        )
        print(f"Adaptive threshold: {threshold:.4f} (k={adaptive_k}, median={np.median(anomaly_score):.4f}, MAD={np.median(np.abs(anomaly_score - np.median(anomaly_score))):.4f})")
    else:
        threshold = float(args.anomaly_threshold)
        print(f"Fixed threshold: {threshold:.4f}")

    temperature = float(args.trust_temperature)
    node_trust = sigmoid_trust(anomaly_score, threshold, temperature)
    print(f"Sigmoid trust: temperature={temperature:.4f}, trust_mean={node_trust.mean():.4f}, trust_min={node_trust.min():.4f}")

    prop_alpha = float(args.trust_propagation_alpha)
    prop_safe_tau = float(args.trust_propagation_safe_tau)
    prop_iters = int(args.trust_propagation_iters)
    if prop_alpha > 0.0:
        node_trust = propagate_trust(
            node_trust, neighbors,
            alpha=prop_alpha,
            safe_tau=prop_safe_tau,
            num_iters=prop_iters,
        )
        print(f"Trust propagation: alpha={prop_alpha}, safe_tau={prop_safe_tau}, iters={prop_iters}, trust_mean={node_trust.mean():.4f}, trust_min={node_trust.min():.4f}")

    abnormal_mask, abnormal_idx = select_abnormal_nodes(
        scores=anomaly_score,
        threshold=threshold,
    )
    abnormal_count = int(abnormal_mask.sum())

    config = {
        "method": f"improved_anomaly_detection_{fusion_method}",
        "selection": "adaptive_mad_threshold",
        "anomaly_threshold": float(threshold),
        "adaptive_threshold_k": adaptive_k,
        "trust_temperature": temperature,
        "trust_propagation_alpha": prop_alpha,
        "trust_propagation_safe_tau": prop_safe_tau,
        "trust_propagation_iters": prop_iters,
        "struct_feat_homophily_weight": float(args.struct_feat_homophily_weight),
        "struct_degree_dev_weight": float(args.struct_degree_dev_weight),
        "self_anomaly_weight": float(0.0 if explicit_weighted else 1.0 - edge_weight),
        "attr_anomaly_weight": float(attr_weight if explicit_weighted else -1.0),
        "struct_anomaly_weight": float(struct_weight if explicit_weighted else -1.0),
        "edge_anomaly_weight": float(edge_weight),
        "edge_anomaly_top_ratio": float(args.edge_anomaly_top_ratio),
        "attr_bottomk_ratio": float(args.attr_bottomk_ratio),
        "attr_expected_topk": int(args.attr_expected_topk),
        "attr_expected_percentile": float(args.attr_expected_percentile),
        "attr_missing_weight": float(args.attr_missing_weight),
        "struct_bottomk_ratio": float(args.struct_bottomk_ratio),
        "struct_min_degree": float(args.struct_min_degree),
        "trust_min_weight": float(args.trust_min_weight),
        "trust_power": float(args.trust_power),
        "trust_msg_temperature": float(args.trust_msg_temperature),
        "trust_msg_min_weight": float(args.trust_msg_min_weight),
        "num_nodes": int(data.num_nodes),
        "num_features": int(features_np.shape[1]),
        "abnormal_nodes": abnormal_count,
        "abnormal_ratio": float(abnormal_count / max(1, data.num_nodes)),
        "attr_trust_mean": float(np.mean(attr_trust)),
        "struct_trust_mean": float(np.mean(struct_trust)),
        "node_trust_mean": float(np.mean(node_trust)),
        "node_trust_min": float(np.min(node_trust)) if node_trust.size else 1.0,
        "anomaly_score_mean": float(np.mean(anomaly_score)),
        "anomaly_score_max": float(np.max(anomaly_score)) if anomaly_score.size else 0.0,
        "feat_homophily_mean": float(np.mean(struct_stats["feat_homophily"])),
        "degree_deviation_mean": float(np.mean(struct_stats["degree_deviation"])),
        **edge_stats,
    }

    save_outputs(
        paths=paths,
        features=features_np.astype(np.float32),
        anomaly_score=anomaly_score,
        abnormal_idx=abnormal_idx.astype(np.int64),
        abnormal_mask=abnormal_mask,
        node_trust=node_trust,
        config=config,
        diagnostic_scores={
            "attr_anomaly": attr_anomaly,
            "struct_anomaly": struct_anomaly,
            "self_anomaly": self_anomaly,
            "edge_anomaly": edge_anomaly,
        },
    )

    print(
        "Experiment 2 (improved) node detection summary: "
        f"abnormal_nodes={abnormal_count}, "
        f"anomaly_mean={config['anomaly_score_mean']:.4f}, "
        f"threshold={threshold:.4f}, "
        f"node_trust_mean={config['node_trust_mean']:.4f}, "
        f"attr_trust_mean={config['attr_trust_mean']:.4f}, "
        f"struct_trust_mean={config['struct_trust_mean']:.4f}"
    )
    print(f"Saved node trust scores: {paths['node_trust_score']}")

if __name__ == "__main__":
    main()
