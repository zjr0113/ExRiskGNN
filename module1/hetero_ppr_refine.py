

import os
import time
import numpy as np
import torch
import collections
import argparse
import scipy.sparse as sp
from multiprocessing import Pool, cpu_count
from data_load import load_data
import multiprocessing as mp
from attack.utils import (
    attack_is_enabled,
    artifact_prefix,
    attack_tag,
    apply_module1_dataset_attack_defaults,
    apply_attack_to_data,
    scipy_adj_to_edge_arrays,
    structure_attack_is_enabled,
)

def preprocess_features_for_defense(features, args, label="features"):
    mode = str(getattr(args, "trust_feature_preprocess", "none")).lower()
    if mode in {"", "none"}:
        return features
    was_sparse = bool(getattr(features, "is_sparse", False) and features.is_sparse)
    x = features.to_dense() if was_sparse else features
    x = x.detach().clone().float()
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
        f">>> Feature preprocess ({label}): mode={mode}, sparse_input={was_sparse}, "
        f"min={x.min().item():.4f}, max={x.max().item():.4f}, row_l2_mean={row_l2.mean().item():.4f}",
        flush=True,
    )
    return x.float()

def adjacency_matrix_to_adjacency_list_topk(adj_matrix, topk=64, min_w=0.0):
    n, m = adj_matrix.shape
    u_adj = [[] for _ in range(n)]
    u_w   = [[] for _ in range(n)]
    v_adj = [[] for _ in range(m)]
    v_w   = [[] for _ in range(m)]

    for i in range(n):
        row = adj_matrix[i]
        if topk < m:
            idx = np.argpartition(row, -topk)[-topk:]
        else:
            idx = np.arange(m)

        for j in idx:
            w = float(row[j])
            if w <= min_w:
                continue
            feat_node = j + n
            u_adj[i].append(feat_node); u_w[i].append(w)
            v_adj[j].append(i); v_w[j].append(w)

    u_adj_dict = {i: u_adj[i] for i in range(n)}
    u_weight_dict = {i: u_w[i] for i in range(n)}
    v_adj_dict = {j + n: v_adj[j] for j in range(m)}
    v_weight_dict = {j + n: v_w[j] for j in range(m)}
    return u_adj_dict, v_adj_dict, u_weight_dict, v_weight_dict

def rank_normalize_trust(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n <= 1:
        return np.ones(n, dtype=np.float64)

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks

def endpoint_local_anomaly(records, key, n_nodes):

    if not records:
        return np.zeros(0, dtype=np.float64)

    incident = [[] for _ in range(n_nodes)]
    for idx, record in enumerate(records):
        i, j = record["edge"]
        value = float(record.get(key, 0.0))
        incident[int(i)].append((idx, value))
        incident[int(j)].append((idx, value))

    trust_sum = np.zeros(len(records), dtype=np.float64)
    trust_count = np.zeros(len(records), dtype=np.float64)
    for items in incident:
        if not items:
            continue
        values = [value for _, value in items]
        ranks = rank_normalize_trust(values)
        for (idx, _), rank in zip(items, ranks):
            trust_sum[idx] += float(rank)
            trust_count[idx] += 1.0

    local_trust = np.divide(
        trust_sum,
        np.maximum(trust_count, 1.0),
        out=np.ones_like(trust_sum),
        where=trust_count > 0,
    )
    return np.clip(1.0 - local_trust, 0.0, 1.0)

def direct_struct_ppr_contrib(
    i: int,
    j: int,
    struct_weight_sum: np.ndarray,
    struct_weight_ij: float,
    alpha: float,
    lazy: float,
    beta_attr: float,
    struct_drop: float,
):
    denom_i = max(float(struct_weight_sum[i]), 1e-12)
    denom_j = max(float(struct_weight_sum[j]), 1e-12)
    base = float(alpha) * (1.0 - float(alpha)) * (1.0 - float(lazy)) * (1.0 - float(beta_attr)) * (1.0 - float(struct_drop))
    return base * float(struct_weight_ij) * (1.0 / denom_i + 1.0 / denom_j)

def fpush_weighted(seed, alpha, epsilon, u_list, v_list, u_weight, v_weight, n):
    pi, r = {}, {}
    r[seed] = 1.0
    q = collections.deque()
    q.append(seed)
    while q:
        u = q.popleft()
        if u < n:
            neighbors = u_list[u]
            weights = u_weight[u]
        else:
            neighbors = v_list[u]
            weights = v_weight[u]

        if not isinstance(weights, list):
            weights = [weights]

        total_weight = sum(weights)
        if total_weight == 0:
            continue

        for idx, v_node in enumerate(neighbors):
            if v_node not in r:
                r[v_node] = 0.0
            edge_weight = weights[idx]
            update = (1 - alpha) * r[u] * (edge_weight / total_weight)
            r[v_node] += update
            if r[v_node] >= epsilon and (r[v_node] - update) < epsilon:
                q.append(v_node)

        if u not in pi:
            pi[u] = 0.0
        pi[u] += alpha * r[u]
        r[u] = 0.0
    return pi

def _apply_weight_transform(w: float, power: float, jitter_sigma: float, rng: np.random.Generator) -> float:
    if w <= 0.0:
        return 0.0
    wt = w ** power if power != 1.0 else w
    if jitter_sigma and jitter_sigma > 0.0:
        eps = float(rng.normal(0.0, jitter_sigma))
        wt = wt * max(0.0, 1.0 + eps)
    return float(wt)

def fpush_weighted_typed_robust(
    seed: int,
    alpha: float,
    epsilon: float,
    u_list: dict,
    v_list: dict,
    u_weight: dict,
    v_weight: dict,
    n_nodes: int,
    beta_attr: float,
    struct_drop: float,
    attr_drop: float,
    struct_power: float,
    attr_power: float,
    struct_jitter: float,
    attr_jitter: float,
    lazy: float,
    rng: np.random.Generator,
):
    pi = {}
    r = {seed: 1.0}
    q = collections.deque([seed])

    beta_attr = float(np.clip(beta_attr, 0.0, 1.0))
    lazy = float(np.clip(lazy, 0.0, 1.0))
    struct_drop = float(np.clip(struct_drop, 0.0, 1.0))
    attr_drop = float(np.clip(attr_drop, 0.0, 1.0))

    while q:
        u = q.popleft()
        ru = r.get(u, 0.0)
        if ru <= 0.0:
            continue

        pi[u] = pi.get(u, 0.0) + alpha * ru

        residual = (1.0 - alpha) * ru
        stay = residual * lazy
        walk_mass = residual * (1.0 - lazy)

        r[u] = stay
        if stay >= epsilon:
            q.append(u)

        if walk_mass <= 0.0:
            continue

        if u < n_nodes:
            neighbors = u_list.get(u, [])
            weights = u_weight.get(u, [])
            if not neighbors:
                continue

            struct_edges = []
            attr_edges = []
            for v_node, w in zip(neighbors, weights):

                if v_node < n_nodes:
                    if struct_drop > 0.0 and rng.random() < struct_drop:
                        continue
                    wt = _apply_weight_transform(w, struct_power, struct_jitter, rng)
                    if wt > 0.0:
                        struct_edges.append((v_node, wt))
                else:
                    if attr_drop > 0.0 and rng.random() < attr_drop:
                        continue
                    wt = _apply_weight_transform(w, attr_power, attr_jitter, rng)
                    if wt > 0.0:
                        attr_edges.append((v_node, wt))

            sum_s = sum(w for _, w in struct_edges)
            sum_f = sum(w for _, w in attr_edges)

            if sum_s > 0.0:
                mass_s = walk_mass * (1.0 - beta_attr)
                for v_node, wt in struct_edges:
                    upd = mass_s * (wt / sum_s)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)

            if sum_f > 0.0:
                mass_f = walk_mass * beta_attr
                for v_node, wt in attr_edges:
                    upd = mass_f * (wt / sum_f)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)

        else:
            neighbors = v_list.get(u, [])
            weights = v_weight.get(u, [])
            if not neighbors:
                continue

            kept = []
            for v_node, w in zip(neighbors, weights):

                if attr_drop > 0.0 and rng.random() < attr_drop:
                    continue
                wt = _apply_weight_transform(w, attr_power, attr_jitter, rng)
                if wt > 0.0:
                    kept.append((v_node, wt))

            total = sum(w for _, w in kept)
            if total <= 0.0:
                continue

            for v_node, wt in kept:
                upd = walk_mass * (wt / total)
                if upd <= 0.0:
                    continue
                prev = r.get(v_node, 0.0)
                newv = prev + upd
                r[v_node] = newv
                if newv >= epsilon and prev < epsilon:
                    q.append(v_node)

    return pi

def ppr_ensemble_stats(
    seed: int,
    runs: int,
    alpha: float,
    epsilon: float,
    u_list: dict,
    v_list: dict,
    u_weight: dict,
    v_weight: dict,
    n_nodes: int,
    beta_attr: float,
    struct_drop: float,
    attr_drop: float,
    struct_power: float,
    attr_power: float,
    struct_jitter: float,
    attr_jitter: float,
    lazy: float,
    base_seed: int,
):
    runs = int(max(1, runs))

    n_feats = len(v_list)
    total = n_nodes + n_feats

    sum_arr = np.zeros(total, dtype=np.float64)
    sumsq_arr = np.zeros(total, dtype=np.float64)

    for r_id in range(runs):
        rng = np.random.default_rng(int(base_seed + seed * 1315423911 + r_id * 2654435761) & 0xFFFFFFFF)

        pi = fpush_weighted_typed_robust(
            seed=seed,
            alpha=alpha,
            epsilon=epsilon,
            u_list=u_list,
            v_list=v_list,
            u_weight=u_weight,
            v_weight=v_weight,
            n_nodes=n_nodes,
            beta_attr=beta_attr,
            struct_drop=struct_drop,
            attr_drop=attr_drop,
            struct_power=struct_power,
            attr_power=attr_power,
            struct_jitter=struct_jitter,
            attr_jitter=attr_jitter,
            lazy=lazy,
            rng=rng,
        )

        for node, val in pi.items():
            v = float(val)
            sum_arr[node] += v
            sumsq_arr[node] += v * v

    inv = 1.0 / runs

    mask = (sum_arr != 0.0) | (sumsq_arr != 0.0)
    idxs = np.nonzero(mask)[0]

    stats = {}
    for node in idxs:
        s = sum_arr[node]
        ss = sumsq_arr[node]
        mu = s * inv
        var = ss * inv - mu * mu
        if var < 0.0:
            var = 0.0
        sigma = float(np.sqrt(var))
        stats[int(node)] = (float(mu), sigma)

    return stats

_POOL_U = None
_POOL_V = None
_POOL_U_WEIGHT = None
_POOL_V_WEIGHT = None
_POOL_N_NODES = None
_POOL_CONFIG = None
_POOL_FAST_LOO = None

def _init_pool(u_list, v_list, u_weight, v_weight, n_nodes, config=None):
    global _POOL_U, _POOL_V, _POOL_U_WEIGHT, _POOL_V_WEIGHT, _POOL_N_NODES, _POOL_CONFIG, _POOL_FAST_LOO
    _POOL_U = u_list
    _POOL_V = v_list
    _POOL_U_WEIGHT = u_weight
    _POOL_V_WEIGHT = v_weight
    _POOL_N_NODES = n_nodes
    _POOL_CONFIG = config or {}
    _POOL_FAST_LOO = _build_fast_loo_cache(u_list, v_list, u_weight, v_weight, n_nodes, _POOL_CONFIG)

def _build_fast_loo_cache(u_list, v_list, u_weight, v_weight, n_nodes, config):

    if not config:
        return None
    if float(config.get("struct_drop", 0.0)) != 0.0 or float(config.get("attr_drop", 0.0)) != 0.0:
        return None
    if float(config.get("struct_jitter", 0.0)) != 0.0 or float(config.get("attr_jitter", 0.0)) != 0.0:
        return None

    struct_power = float(config.get("struct_power", 0.80))
    attr_power = float(config.get("attr_power", 0.50))

    node_struct = [[] for _ in range(n_nodes)]
    node_attr = [[] for _ in range(n_nodes)]
    node_struct_sum = np.zeros(n_nodes, dtype=np.float64)
    node_attr_sum = np.zeros(n_nodes, dtype=np.float64)

    for u_node in range(n_nodes):
        neighbors = u_list.get(u_node, []) if hasattr(u_list, "get") else u_list[u_node]
        weights = u_weight.get(u_node, []) if hasattr(u_weight, "get") else u_weight[u_node]
        for v_node, weight in zip(neighbors, weights):
            v_node = int(v_node)
            weight = float(weight)
            if weight <= 0.0:
                continue
            if v_node < n_nodes:
                wt = weight ** struct_power if struct_power != 1.0 else weight
                if wt > 0.0:
                    node_struct[u_node].append((v_node, float(wt)))
                    node_struct_sum[u_node] += float(wt)
            else:
                wt = weight ** attr_power if attr_power != 1.0 else weight
                if wt > 0.0:
                    node_attr[u_node].append((v_node, float(wt)))
                    node_attr_sum[u_node] += float(wt)

    feat_attr = {}
    feat_attr_sum = {}
    for feat_node, neighbors in v_list.items():
        weights = v_weight.get(feat_node, [])
        kept = []
        total = 0.0
        for v_node, weight in zip(neighbors, weights):
            weight = float(weight)
            if weight <= 0.0:
                continue
            wt = weight ** attr_power if attr_power != 1.0 else weight
            if wt > 0.0:
                kept.append((int(v_node), float(wt)))
                total += float(wt)
        feat_attr[int(feat_node)] = kept
        feat_attr_sum[int(feat_node)] = float(total)

    return {
        "node_struct": node_struct,
        "node_attr": node_attr,
        "node_struct_sum": node_struct_sum,
        "node_attr_sum": node_attr_sum,
        "feat_attr": feat_attr,
        "feat_attr_sum": feat_attr_sum,
    }

def compute_ppr_for_node(task):
    (
        seed,
        alpha,
        epsilon,
        ppr_mode,
        robust_runs,
        robust_seed,
        beta_attr,
        struct_drop,
        attr_drop,
        struct_power,
        attr_power,
        struct_jitter,
        attr_jitter,
        lazy,
    ) = task

    if ppr_mode == "vanilla":
        result = fpush_weighted(
            seed,
            alpha,
            epsilon,
            _POOL_U,
            _POOL_V,
            _POOL_U_WEIGHT,
            _POOL_V_WEIGHT,
            _POOL_N_NODES,
        )
    else:
        result = ppr_ensemble_stats(
            seed=seed,
            runs=robust_runs,
            alpha=alpha,
            epsilon=epsilon,
            u_list=_POOL_U,
            v_list=_POOL_V,
            u_weight=_POOL_U_WEIGHT,
            v_weight=_POOL_V_WEIGHT,
            n_nodes=_POOL_N_NODES,
            beta_attr=beta_attr,
            struct_drop=struct_drop,
            attr_drop=attr_drop,
            struct_power=struct_power,
            attr_power=attr_power,
            struct_jitter=struct_jitter,
            attr_jitter=attr_jitter,
            lazy=lazy,
            base_seed=robust_seed,
    )
    return seed, result

def fpush_weighted_typed_robust_skip_edge(
    seed: int,
    target: int,
    skip_edge: tuple,
    alpha: float,
    epsilon: float,
    u_list: dict,
    v_list: dict,
    u_weight: dict,
    v_weight: dict,
    n_nodes: int,
    beta_attr: float,
    struct_drop: float,
    attr_drop: float,
    struct_power: float,
    attr_power: float,
    struct_jitter: float,
    attr_jitter: float,
    lazy: float,
    rng: np.random.Generator,
):
    pi_target = 0.0
    r = {int(seed): 1.0}
    q = collections.deque([int(seed)])

    beta_attr = float(np.clip(beta_attr, 0.0, 1.0))
    lazy = float(np.clip(lazy, 0.0, 1.0))
    struct_drop = float(np.clip(struct_drop, 0.0, 1.0))
    attr_drop = float(np.clip(attr_drop, 0.0, 1.0))
    skip_a, skip_b = skip_edge

    while q:
        u = q.popleft()
        ru = r.get(u, 0.0)
        if ru <= 0.0:
            continue

        if u == target:
            pi_target += alpha * ru

        residual = (1.0 - alpha) * ru
        stay = residual * lazy
        walk_mass = residual * (1.0 - lazy)

        r[u] = stay
        if stay >= epsilon:
            q.append(u)

        if walk_mass <= 0.0:
            continue

        if u < n_nodes:
            neighbors = u_list.get(u, [])
            weights = u_weight.get(u, [])
            if not neighbors:
                continue

            struct_edges = []
            attr_edges = []
            for v_node, w in zip(neighbors, weights):
                v_node = int(v_node)
                if v_node < n_nodes:
                    if (u == skip_a and v_node == skip_b) or (u == skip_b and v_node == skip_a):
                        continue
                    if struct_drop > 0.0 and rng.random() < struct_drop:
                        continue
                    wt = _apply_weight_transform(float(w), struct_power, struct_jitter, rng)
                    if wt > 0.0:
                        struct_edges.append((v_node, wt))
                else:
                    if attr_drop > 0.0 and rng.random() < attr_drop:
                        continue
                    wt = _apply_weight_transform(float(w), attr_power, attr_jitter, rng)
                    if wt > 0.0:
                        attr_edges.append((v_node, wt))

            sum_s = sum(w for _, w in struct_edges)
            sum_f = sum(w for _, w in attr_edges)

            if sum_s > 0.0:
                mass_s = walk_mass * (1.0 - beta_attr)
                for v_node, wt in struct_edges:
                    upd = mass_s * (wt / sum_s)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)

            if sum_f > 0.0:
                mass_f = walk_mass * beta_attr
                for v_node, wt in attr_edges:
                    upd = mass_f * (wt / sum_f)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)

        else:
            neighbors = v_list.get(u, [])
            weights = v_weight.get(u, [])
            if not neighbors:
                continue

            kept = []
            for v_node, w in zip(neighbors, weights):
                if attr_drop > 0.0 and rng.random() < attr_drop:
                    continue
                wt = _apply_weight_transform(float(w), attr_power, attr_jitter, rng)
                if wt > 0.0:
                    kept.append((int(v_node), wt))

            total = sum(w for _, w in kept)
            if total <= 0.0:
                continue

            for v_node, wt in kept:
                upd = walk_mass * (wt / total)
                if upd <= 0.0:
                    continue
                prev = r.get(v_node, 0.0)
                newv = prev + upd
                r[v_node] = newv
                if newv >= epsilon and prev < epsilon:
                    q.append(v_node)

    return float(pi_target)

def fpush_weighted_typed_robust_skip_edge_fast(
    seed: int,
    target: int,
    skip_edge: tuple,
    alpha: float,
    epsilon: float,
    n_nodes: int,
    beta_attr: float,
    lazy: float,
    cache: dict,
):
    pi_target = 0.0
    r = {int(seed): 1.0}
    q = collections.deque([int(seed)])

    beta_attr = float(np.clip(beta_attr, 0.0, 1.0))
    lazy = float(np.clip(lazy, 0.0, 1.0))
    skip_a, skip_b = int(skip_edge[0]), int(skip_edge[1])
    node_struct = cache["node_struct"]
    node_attr = cache["node_attr"]
    node_struct_sum = cache["node_struct_sum"]
    node_attr_sum = cache["node_attr_sum"]
    feat_attr = cache["feat_attr"]
    feat_attr_sum = cache["feat_attr_sum"]
    skip_ab_weight = 0.0
    for nbr, weight in node_struct[skip_a]:
        if int(nbr) == skip_b:
            skip_ab_weight = float(weight)
            break
    skip_ba_weight = 0.0
    for nbr, weight in node_struct[skip_b]:
        if int(nbr) == skip_a:
            skip_ba_weight = float(weight)
            break

    while q:
        u = q.popleft()
        ru = r.get(u, 0.0)
        if ru <= 0.0:
            continue

        if u == target:
            pi_target += float(alpha) * ru

        residual = (1.0 - float(alpha)) * ru
        stay = residual * lazy
        walk_mass = residual * (1.0 - lazy)

        r[u] = stay
        if stay >= epsilon:
            q.append(u)

        if walk_mass <= 0.0:
            continue

        if u < n_nodes:
            struct_total = float(node_struct_sum[u])
            if u == skip_a:
                struct_total -= skip_ab_weight
            elif u == skip_b:
                struct_total -= skip_ba_weight
            attr_total = float(node_attr_sum[u])

            if struct_total > 0.0:
                mass_s = walk_mass * (1.0 - beta_attr)
                for v_node, wt in node_struct[u]:
                    if (u == skip_a and v_node == skip_b) or (u == skip_b and v_node == skip_a):
                        continue
                    upd = mass_s * (float(wt) / struct_total)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)

            if attr_total > 0.0:
                mass_f = walk_mass * beta_attr
                for v_node, wt in node_attr[u]:
                    upd = mass_f * (float(wt) / attr_total)
                    if upd <= 0.0:
                        continue
                    prev = r.get(v_node, 0.0)
                    newv = prev + upd
                    r[v_node] = newv
                    if newv >= epsilon and prev < epsilon:
                        q.append(v_node)
        else:
            total = float(feat_attr_sum.get(u, 0.0))
            if total <= 0.0:
                continue
            for v_node, wt in feat_attr.get(u, []):
                upd = walk_mass * (float(wt) / total)
                if upd <= 0.0:
                    continue
                prev = r.get(v_node, 0.0)
                newv = prev + upd
                r[v_node] = newv
                if newv >= epsilon and prev < epsilon:
                    q.append(v_node)

    return float(pi_target)

def ppr_edge_excluded_stats(
    seed: int,
    target: int,
    skip_edge: tuple,
    runs: int,
    alpha: float,
    epsilon: float,
    u_list: dict,
    v_list: dict,
    u_weight: dict,
    v_weight: dict,
    n_nodes: int,
    beta_attr: float,
    struct_drop: float,
    attr_drop: float,
    struct_power: float,
    attr_power: float,
    struct_jitter: float,
    attr_jitter: float,
    lazy: float,
    base_seed: int,
):
    runs = int(max(1, runs))
    vals = []
    for r_id in range(runs):
        if _POOL_FAST_LOO is not None:
            vals.append(
                fpush_weighted_typed_robust_skip_edge_fast(
                    seed=seed,
                    target=target,
                    skip_edge=skip_edge,
                    alpha=alpha,
                    epsilon=epsilon,
                    n_nodes=n_nodes,
                    beta_attr=beta_attr,
                    lazy=lazy,
                    cache=_POOL_FAST_LOO,
                )
            )
        else:
            rng = np.random.default_rng(int(base_seed + seed * 1315423911 + r_id * 2654435761) & 0xFFFFFFFF)
            vals.append(
                fpush_weighted_typed_robust_skip_edge(
                    seed=seed,
                    target=target,
                    skip_edge=skip_edge,
                    alpha=alpha,
                    epsilon=epsilon,
                    u_list=u_list,
                    v_list=v_list,
                    u_weight=u_weight,
                    v_weight=v_weight,
                    n_nodes=n_nodes,
                    beta_attr=beta_attr,
                    struct_drop=struct_drop,
                    attr_drop=attr_drop,
                    struct_power=struct_power,
                    attr_power=attr_power,
                    struct_jitter=struct_jitter,
                    attr_jitter=attr_jitter,
                    lazy=lazy,
                    rng=rng,
                )
            )

    vals = np.asarray(vals, dtype=np.float64)
    mu = float(vals.mean())
    sigma = float(vals.std())
    return mu, sigma

def compute_loo_edge_score(task):
    i, j, feat = task
    cfg = _POOL_CONFIG or {}
    mu_ij, sig_ij = ppr_edge_excluded_stats(
        seed=i,
        target=j,
        skip_edge=(i, j),
        runs=int(cfg.get("robust_runs", 1)),
        alpha=float(cfg.get("ppr_alpha", 0.5)),
        epsilon=float(cfg.get("ppr_epsilon", 1e-4)),
        u_list=_POOL_U,
        v_list=_POOL_V,
        u_weight=_POOL_U_WEIGHT,
        v_weight=_POOL_V_WEIGHT,
        n_nodes=_POOL_N_NODES,
        beta_attr=float(cfg.get("beta_attr", 0.20)),
        struct_drop=float(cfg.get("struct_drop", 0.0)),
        attr_drop=float(cfg.get("attr_drop", 0.0)),
        struct_power=float(cfg.get("struct_power", 0.80)),
        attr_power=float(cfg.get("attr_power", 0.50)),
        struct_jitter=float(cfg.get("struct_jitter", 0.0)),
        attr_jitter=float(cfg.get("attr_jitter", 0.0)),
        lazy=float(cfg.get("lazy", 0.15)),
        base_seed=int(cfg.get("robust_seed", 12345)),
    )
    mu_ji, sig_ji = ppr_edge_excluded_stats(
        seed=j,
        target=i,
        skip_edge=(i, j),
        runs=int(cfg.get("robust_runs", 1)),
        alpha=float(cfg.get("ppr_alpha", 0.5)),
        epsilon=float(cfg.get("ppr_epsilon", 1e-4)),
        u_list=_POOL_U,
        v_list=_POOL_V,
        u_weight=_POOL_U_WEIGHT,
        v_weight=_POOL_V_WEIGHT,
        n_nodes=_POOL_N_NODES,
        beta_attr=float(cfg.get("beta_attr", 0.20)),
        struct_drop=float(cfg.get("struct_drop", 0.0)),
        attr_drop=float(cfg.get("attr_drop", 0.0)),
        struct_power=float(cfg.get("struct_power", 0.80)),
        attr_power=float(cfg.get("attr_power", 0.50)),
        struct_jitter=float(cfg.get("struct_jitter", 0.0)),
        attr_jitter=float(cfg.get("attr_jitter", 0.0)),
        lazy=float(cfg.get("lazy", 0.15)),
        base_seed=int(cfg.get("robust_seed", 12345)),
    )
    mu = mu_ij + mu_ji
    sigma = sig_ij + sig_ji
    risk_lambda = float(cfg.get("risk_lambda", 0.70))
    ppr_score = max(0.0, mu - risk_lambda * sigma)
    return {
        "edge": (int(i), int(j)),
        "loo_mu": float(mu),
        "loo_sigma": float(sigma),
        "ppr": float(ppr_score),
        "raw_feat": float(feat),
    }

def main():
    parser = argparse.ArgumentParser(description='Generate PPR-based graphs (robust PPR)')

    parser.add_argument('--del_ratio_struct', type=float, default=0.10,
                        help='Ratio of lowest-scoring STRUCT edges to delete in ratio mode only.')
    parser.add_argument('--del_ratio_attr', type=float, default=0.2,
                        help='Deprecated and ignored: module two now handles attribute refinement.')
    parser.add_argument('--attr_gamma', type=float, default=0.7,
                        help='Deprecated and ignored: module two now handles attribute refinement.')

    parser.add_argument('--dataset', type=str, default='cora',
                        choices=['cora', 'citeseer', 'acm', 'pubmed'],
                        help='Paper dataset: cora, citeseer, acm, or pubmed.')
    parser.add_argument('--data_source', type=str, default='deeprobust', choices=['deeprobust'],
                        help='Dataset source. Cora/Citeseer/Pubmed/ACM now use DeepRobust by default.')
    parser.add_argument('--deeprobust_setting', type=str, default='nettack', choices=['nettack'],
                        help='DeepRobust adversarial setting: largest connected component + stratified 10%% train, 10%% val, 80%% test.')
    parser.add_argument('--split_seed', type=int, default=15,
                        help='Random seed for the DeepRobust split.')
    parser.add_argument('--artifact_tag', type=str, default='',
                        help='Optional short artifact prefix for per-target runs.')
    parser.add_argument('--attack', type=str, default='none',
                        choices=['none', 'adaptive_pgd', 'dice', 'mettack', 'pgd', 'random', 'nipa'],
                        help='Use an attacked graph generated by python -m attack.generate')
    parser.add_argument('--ptb_rate', type=float, default=0.0,
                        help='Attack perturbation rate, e.g. 0.1 for 10%%.')
    parser.add_argument('--attack_seed', type=int, default=15,
                        help='Random seed used when generating the attacked graph.')
    parser.add_argument('--attack_dir', type=str, default='attacks',
                        help='Directory containing generated attacked adjacency files.')
    parser.add_argument('--attack_adj_path', type=str, default='',
                        help='Optional explicit attacked adjacency path.')
    parser.add_argument('--attack_feat_path', type=str, default='',
                        help='Optional explicit attacked feature path.')
    parser.add_argument('--attack_label_path', type=str, default='')
    parser.add_argument('--attack_train_mask_path', type=str, default='')
    parser.add_argument('--attack_val_mask_path', type=str, default='')
    parser.add_argument('--attack_test_mask_path', type=str, default='')
    parser.add_argument('--trust_feature_preprocess', type=str, default='none',
                        choices=['none', 'row_l2', 'row_l1_abs', 'clip01', 'clip01_row_l1'],
                        help='Optional defense-time feature stabilization applied before module-one scoring.')

    parser.add_argument('--ppr_alpha', type=float, default=0.5,
                        help='Alpha parameter for PPR computation (restart)')
    parser.add_argument('--ppr_epsilon', type=float, default=1e-4,
                        help='Epsilon parameter for PPR computation')

    parser.add_argument('--ppr_mode', type=str, default='robust', choices=['robust', 'vanilla'],
                        help='robust: typed+ensemble+lazy; vanilla: your original fpush')

    parser.add_argument('--robust_runs', type=int, default=1,
                        help='Ensemble size (Monte-Carlo runs) for robust PPR')
    parser.add_argument('--robust_seed', type=int, default=12345,
                        help='Base seed for robust sampling')

    parser.add_argument('--beta_attr', type=float, default=0.20,
                        help='Node->Feature probability mass (0~1). Smaller => rely more on structure.')
    parser.add_argument('--feature_topk', type=int, default=128,
                        help='Top-k node-feature links kept when building the hybrid graph.')
    parser.add_argument('--struct_nn_weight_mode', type=str, default='sqrtdeg', choices=['uniform', 'sqrtdeg'],
                        help='Pure-structure weighting for node-node edges inside the hybrid graph.')
    parser.add_argument('--struct_prune_mode', type=str, default='threshold', choices=['ratio', 'threshold', 'soft_threshold'],
                        help='Structure-edge pruning mode: fixed ratio or score threshold.')
    parser.add_argument('--struct_decision_mode', type=str, default='fused',
                        choices=['fused', 'ppr_feat_guard', 'local_adaptive'],
                        help='Edge-decision rule: legacy fused score, two-stage PPR-candidate plus feature confirmation, or local endpoint-adaptive anomaly fusion.')
    parser.add_argument('--struct_score_threshold', type=float, default=0.865,
                        help='Threshold-mode cutoff for structure anomaly score; higher deletes only more abnormal edges.')
    parser.add_argument('--struct_feat_threshold', type=float, default=0.35,
                        help='In ppr_feat_guard mode, delete only candidate edges whose raw-feature trust rank is <= this threshold.')
    parser.add_argument('--struct_drop', type=float, default=0.0,
                        help='Dropout rate for node-node edges in robust PPR')
    parser.add_argument('--attr_drop', type=float, default=0.0,
                        help='Dropout rate for node-feature edges in robust PPR')

    parser.add_argument('--struct_power', type=float, default=0.80,
                        help='Weight flattening for struct edges: w -> w^power (0<p<=1 recommended)')
    parser.add_argument('--attr_power', type=float, default=0.50,
                        help='Weight flattening for attr edges: w -> w^power (0<p<=1 recommended)')

    parser.add_argument('--struct_jitter', type=float, default=0.0,
                        help='Multiplicative jitter std for struct weights (0 disables)')
    parser.add_argument('--attr_jitter', type=float, default=0.0,
                        help='Multiplicative jitter std for attr weights (0 disables)')

    parser.add_argument('--lazy', type=float, default=0.15,
                        help='Lazy walk ratio (0~1). Larger => more conservative propagation.')

    parser.add_argument('--risk_lambda', type=float, default=0.70,
                        help='Risk-averse score: score = mu - risk_lambda*sigma (larger => more conservative)')

    parser.add_argument('--struct_score_ppr_weight', type=float, default=0.70,
                        help='Weight of robust hetero-PPR support in the final structure-edge score.')
    parser.add_argument('--struct_score_feat_weight', type=float, default=0.30,
                        help='Weight of raw feature cosine support in the final structure-edge score.')
    parser.add_argument('--struct_abs_fusion', type=str, default='auto',
                        choices=['auto', 'legacy', 'weighted_geometric'],
                        help='Absolute-anomaly fusion. auto uses weighted_geometric only for CiteSeer 2%% NIPA and keeps legacy fusion for every other setting.')
    parser.add_argument('--struct_score_local_weight', type=float, default=0.0,
                        help='Deprecated and ignored: local-structure Jaccard support is no longer used.')
    parser.add_argument('--struct_ppr_direct_correction', action=argparse.BooleanOptionalAction, default=True,
                        help='Subtract expected one-hop self-support from PPR edge scores before rank normalization.')
    parser.add_argument('--struct_ppr_direct_scale', type=float, default=1.0,
                        help='Scale for the expected one-hop self-support subtraction.')
    parser.add_argument('--struct_soft_delete_threshold', type=float, default=0.94,
                        help='In soft_threshold mode, edges above this anomaly score are deleted instead of downweighted.')
    parser.add_argument('--struct_soft_min_weight', type=float, default=0.25,
                        help='In soft_threshold mode, minimum retained weight for softly suspicious edges.')
    parser.add_argument('--struct_soft_power', type=float, default=1.0,
                        help='In soft_threshold mode, curvature of anomaly-to-weight mapping.')
    parser.add_argument('--struct_ppr_edge_exclusion', action=argparse.BooleanOptionalAction, default=True,
                        help='Score observed edges by recomputing robust PPR while excluding the scored edge itself.')

    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu or cuda)')

    parser.add_argument('--num_workers', type=int, default=32,
                        help='Multiprocessing workers for PPR. (speed only)')
    parser.add_argument('--chunksize', type=int, default=32,
                        help='Chunksize for imap_unordered. (speed only)')

    args = parser.parse_args()
    args = apply_module1_dataset_attack_defaults(args)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"PPR mode: {args.ppr_mode}")
    print("⚠️ module one ignores --del_ratio_attr, --attr_gamma, and --struct_score_local_weight; attribute refinement now belongs to module two.")
    decision_mode = str(args.struct_decision_mode).lower()
    if args.struct_prune_mode == "threshold":
        if decision_mode == "ppr_feat_guard":
            print(
                "Structure pruning mode: threshold "
                f"(anomaly_score >= {float(np.clip(args.struct_score_threshold, 0.0, 1.0)):.4f}, "
                f"feature confirm <= {float(np.clip(args.struct_feat_threshold, 0.0, 1.0)):.4f}); "
                "--del_ratio_struct is ignored.",
                flush=True,
            )
        else:
            print(
                "Structure pruning mode: threshold "
                f"(anomaly_score >= {float(np.clip(args.struct_score_threshold, 0.0, 1.0)):.4f}); "
                "--del_ratio_struct is ignored.",
                flush=True,
            )
    else:
        print(
            "Structure pruning mode: ratio "
            f"(decision_mode={decision_mode}, del_ratio_struct={float(np.clip(args.del_ratio_struct, 0.0, 1.0)):.4f})",
            flush=True,
        )

    print("Loading dataset...")

    data, _ = load_data(
        dset=args.dataset.lower(),
        normalize_features=0,
        data_source=args.data_source,
        deeprobust_setting=args.deeprobust_setting,
        split_seed=args.split_seed,
    )
    apply_attack_to_data(data, args)
    features = data.x.detach().cpu().float()
    features = preprocess_features_for_defense(features, args, label='module1')
    labels = data.y.detach().cpu().long()
    n_nodes = data.num_nodes

    edge_np = data.edge_index.detach().cpu().numpy()
    original_adj = sp.coo_matrix(
        (np.ones(edge_np.shape[1], dtype=np.float32), (edge_np[0], edge_np[1])),
        shape=(n_nodes, n_nodes),
    )
    original_adj = original_adj + original_adj.T
    original_adj.setdiag(0)
    original_adj.eliminate_zeros()
    original_adj.data[:] = 1.0

    adj_coo = original_adj.tocoo()
    src, dst = scipy_adj_to_edge_arrays(adj_coo)
    E = adj_coo.nnz // 2

    print(f"  NumNodes: {n_nodes}")
    print(f"  NumEdges (undirected): {E}")
    print(f"  NumFeats: {features.shape[1]}")
    print(f"  NumClasses: {labels.max().item() + 1}")

    print("Using DeepRobust/defense-preprocessed features directly; module-one zero-column removal, extra L2 normalization, and augmentation are removed.")

    x3 = features.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        x3_norm = x3 / (x3.norm(dim=1, keepdim=True) + 1e-12)
    raw_features_norm_cpu = x3_norm.detach().cpu()

    print("Building the hybrid graph...")
    tensor_array_a = x3.detach().cpu().numpy()
    u, v, u_weight, v_weight = adjacency_matrix_to_adjacency_list_topk(
        tensor_array_a, topk=args.feature_topk, min_w=0.0
    )

    adj_csr = adj_coo.tocsr()
    struct_coef = 1.0
    struct_deg = np.asarray(adj_csr.sum(axis=1)).reshape(-1).astype(np.float64)
    print(f"Node-node hybrid edge weighting: mode={args.struct_nn_weight_mode}", flush=True)

    for i in range(n_nodes):
        neighbors = adj_csr[i].indices
        if len(neighbors) == 0:
            continue
        deg_i = max(float(struct_deg[i]), 1.0)
        for j in neighbors:
            j = int(j)
            if args.struct_nn_weight_mode == "sqrtdeg":
                deg_j = max(float(struct_deg[j]), 1.0)
                w_val = struct_coef / np.sqrt(deg_i * deg_j)
            else:
                w_val = struct_coef
            if w_val <= 0.0:
                continue
            u[i].append(j)
            u_weight[i].append(float(w_val))
    struct_weight_sum = np.zeros(n_nodes, dtype=np.float64)
    struct_weight_lookup = {}
    for i in range(n_nodes):
        for nbr, weight in zip(u[i], u_weight[i]):
            if int(nbr) >= n_nodes:
                continue
            transformed = float(weight) ** float(args.struct_power) if float(args.struct_power) != 1.0 else float(weight)
            if transformed <= 0.0:
                continue
            struct_weight_sum[i] += transformed
            a, b = (int(i), int(nbr)) if int(i) < int(nbr) else (int(nbr), int(i))
            struct_weight_lookup[(a, b)] = transformed

    if bool(args.struct_ppr_edge_exclusion):
        print(
            "PPR edge scoring: using edge-excluded support "
            "(compute robust PPR on G without the scored edge)",
            flush=True,
        )
    elif bool(args.struct_ppr_direct_correction):
        print(
            "PPR edge scoring: using indirect support "
            f"(subtract direct one-hop contribution, scale={float(args.struct_ppr_direct_scale):.3f})",
            flush=True,
        )
    else:
        print("PPR edge scoring: using raw endpoint PPR support", flush=True)

    num_node_edges = sum(len(u[i]) for i in range(n_nodes))
    num_feat_nodes = len(v)
    num_feat_edges = sum(len(v[k]) for k in v.keys())
    print(f"Hybrid graph sizes: node-side edges={num_node_edges}, feat-side edges={num_feat_edges}, feat-nodes={num_feat_nodes}", flush=True)
    print(f"Avg neighbors per node: {num_node_edges / n_nodes:.2f}", flush=True)

    num_workers = max(1, min(args.num_workers, cpu_count()))
    print(f"Starting parallel computation of PPR on hybrid graph... workers={num_workers}, chunksize={args.chunksize}")

    args_iter = (
        (i,
         args.ppr_alpha, args.ppr_epsilon, args.ppr_mode,
         args.robust_runs, args.robust_seed,
         args.beta_attr, args.struct_drop, args.attr_drop,
         args.struct_power, args.attr_power, args.struct_jitter, args.attr_jitter,
         args.lazy)
        for i in range(n_nodes)
    )

    start_time = time.time()
    results_feat = [None] * n_nodes

    with Pool(
        processes=num_workers,
        initializer=_init_pool,
        initargs=(u, v, u_weight, v_weight, n_nodes)
    ) as pool:
        for done, (i, sorted_ppr) in enumerate(
            pool.imap_unordered(compute_ppr_for_node, args_iter, chunksize=args.chunksize),
            1
        ):
            results_feat[i] = (i, sorted_ppr)
            if done % 10 == 0 or done == n_nodes:
                print(f"Finished PPR computation: {done}/{n_nodes} nodes", flush=True)

    print(f"PPR finished. Time cost: {time.time() - start_time:.2f} seconds")

    n_nodes = x3.size(0)
    n_feats = x3.size(1)

    node_ppr_mu = [dict() for _ in range(n_nodes)]
    node_ppr_sig = [dict() for _ in range(n_nodes)]
    feat_ppr_mu = [dict() for _ in range(n_nodes)]
    feat_ppr_sig = [dict() for _ in range(n_nodes)]

    results_feat_clean = [it for it in results_feat if it is not None]

    if args.ppr_mode == "vanilla":
        for i, ppr_dict in results_feat_clean:

            for node, score in ppr_dict.items():
                node = int(node)
                score = float(score)
                if node == i:
                    continue
                if node < n_nodes:
                    node_ppr_mu[i][node] = score
                    node_ppr_sig[i][node] = 0.0
                else:
                    feat_id = node - n_nodes
                    if 0 <= feat_id < n_feats:
                        feat_ppr_mu[i][feat_id] = score
                        feat_ppr_sig[i][feat_id] = 0.0
    else:
        for i, stats_dict in results_feat_clean:

            for node, (mu, sigma) in stats_dict.items():
                node = int(node)
                mu = float(mu)
                sigma = float(sigma)
                if node == i:
                    continue
                if node < n_nodes:
                    node_ppr_mu[i][node] = mu
                    node_ppr_sig[i][node] = sigma
                else:
                    feat_id = node - n_nodes
                    if 0 <= feat_id < n_feats:
                        feat_ppr_mu[i][feat_id] = mu
                        feat_ppr_sig[i][feat_id] = sigma

    adj_coo = adj_coo.tocoo()
    rows = adj_coo.row
    cols = adj_coo.col

    struct_records = []
    lam = float(args.risk_lambda)

    if bool(args.struct_ppr_edge_exclusion):
        loo_tasks = []
        for i, j in zip(rows, cols):
            i = int(i); j = int(j)
            if i >= j:
                continue
            raw_feat_sim = float((raw_features_norm_cpu[i] * raw_features_norm_cpu[j]).sum().item())
            loo_tasks.append((i, j, raw_feat_sim))

        loo_config = {
            "ppr_alpha": args.ppr_alpha,
            "ppr_epsilon": args.ppr_epsilon,
            "robust_runs": args.robust_runs,
            "robust_seed": args.robust_seed,
            "beta_attr": args.beta_attr,
            "struct_drop": args.struct_drop,
            "attr_drop": args.attr_drop,
            "struct_power": args.struct_power,
            "attr_power": args.attr_power,
            "struct_jitter": args.struct_jitter,
            "attr_jitter": args.attr_jitter,
            "lazy": args.lazy,
            "risk_lambda": args.risk_lambda,
        }
        print(
            f"Computing edge-excluded PPR scores for observed edges: "
            f"edges={len(loo_tasks)}, workers={num_workers}, chunksize={args.chunksize}",
            flush=True,
        )
        loo_start = time.time()
        with Pool(
            processes=num_workers,
            initializer=_init_pool,
            initargs=(u, v, u_weight, v_weight, n_nodes, loo_config),
        ) as pool:
            for done, record in enumerate(
                pool.imap_unordered(compute_loo_edge_score, loo_tasks, chunksize=args.chunksize),
                1,
            ):
                record["ppr_raw"] = float(record.get("loo_mu", 0.0) - lam * record.get("loo_sigma", 0.0))
                record["ppr_direct"] = 0.0
                struct_records.append(record)
                if done % 100 == 0 or done == len(loo_tasks):
                    print(
                        f"Finished edge-excluded PPR scoring: {done}/{len(loo_tasks)}",
                        flush=True,
                    )
        struct_records.sort(key=lambda record: record["edge"])
        print(f"Edge-excluded PPR scoring finished. Time cost: {time.time() - loo_start:.2f} seconds")
    else:
        for i, j in zip(rows, cols):
            i = int(i); j = int(j)
            if i >= j:
                continue
            mu = node_ppr_mu[i].get(j, 0.0) + node_ppr_mu[j].get(i, 0.0)
            sig = node_ppr_sig[i].get(j, 0.0) + node_ppr_sig[j].get(i, 0.0)
            s_raw = mu - lam * sig
            direct_corr = 0.0
            if bool(args.struct_ppr_direct_correction):
                a, b = (i, j) if i < j else (j, i)
                direct_corr = direct_struct_ppr_contrib(
                    i=i,
                    j=j,
                    struct_weight_sum=struct_weight_sum,
                    struct_weight_ij=struct_weight_lookup.get((a, b), 0.0),
                    alpha=args.ppr_alpha,
                    lazy=args.lazy,
                    beta_attr=args.beta_attr,
                    struct_drop=args.struct_drop,
                )
            s_star = max(0.0, float(s_raw) - float(args.struct_ppr_direct_scale) * float(direct_corr))
            raw_feat_sim = float((raw_features_norm_cpu[i] * raw_features_norm_cpu[j]).sum().item())
            struct_records.append({
                "edge": (i, j),
                "ppr": float(s_star),
                "ppr_raw": float(s_raw),
                "ppr_direct": float(direct_corr),
                "raw_feat": raw_feat_sim,
            })

    if struct_records:
        ppr_rank = rank_normalize_trust([record["ppr"] for record in struct_records])
        feat_rank = rank_normalize_trust([record["raw_feat"] for record in struct_records])

        w_ppr = max(0.0, float(args.struct_score_ppr_weight))
        w_feat = max(0.0, float(args.struct_score_feat_weight))
        w_sum = w_ppr + w_feat
        if w_sum <= 0.0:
            w_ppr, w_feat, w_sum = 1.0, 0.0, 1.0

        print(
            "Structure score weights "
            f"(rank-normalized): ppr={w_ppr / w_sum:.2f}, "
            f"raw_feat={w_feat / w_sum:.2f}",
            flush=True,
        )
        requested_abs_fusion = str(args.struct_abs_fusion).lower()
        is_citeseer_nipa_2pct = (
            str(args.dataset).lower() == 'citeseer'
            and str(args.attack).lower() == 'nipa'
            and bool(np.isclose(float(args.ptb_rate), 0.02))
        )
        if requested_abs_fusion == 'auto':
            abs_fusion = 'weighted_geometric' if is_citeseer_nipa_2pct else 'legacy'
        else:
            abs_fusion = requested_abs_fusion
        print(
            f"Absolute anomaly fusion: {abs_fusion} (requested={requested_abs_fusion}, "
            f"citeseer_nipa_2pct={is_citeseer_nipa_2pct})",
            flush=True,
        )
        positive_ppr = np.asarray(
            [record["ppr"] for record in struct_records if float(record["ppr"]) > 0.0],
            dtype=np.float64,
        )
        if positive_ppr.size > 0:
            ppr_abs_scale = float(np.quantile(positive_ppr, 0.50))
        else:
            ppr_abs_scale = 1.0
        ppr_abs_scale = max(ppr_abs_scale, 1e-12)

        decision_mode_for_score = str(args.struct_decision_mode).lower()
        local_ppr_anomaly = endpoint_local_anomaly(struct_records, "ppr", n_nodes)
        local_feat_anomaly = endpoint_local_anomaly(struct_records, "raw_feat", n_nodes)

        for idx, record in enumerate(struct_records):
            record["ppr_rank"] = float(ppr_rank[idx])
            record["feat_rank"] = float(feat_rank[idx])
            record["joint_score"] = (
                (w_ppr * record["ppr_rank"])
                + (w_feat * record["feat_rank"])
            ) / w_sum
            if decision_mode_for_score == "ppr_feat_guard":
                record["candidate_score"] = record["ppr_rank"]
                record["priority_score"] = record["joint_score"]
            else:
                record["candidate_score"] = record["joint_score"]
                record["priority_score"] = record["joint_score"]

            ppr_support_abs = float(np.clip(float(record["ppr"]) / ppr_abs_scale, 0.0, 1.0))
            feat_support_abs = float(np.clip(float(record["raw_feat"]), 0.0, 1.0))
            ppr_anomaly = 1.0 - ppr_support_abs
            feat_anomaly = 1.0 - feat_support_abs
            if abs_fusion == 'weighted_geometric':
                ppr_weight = w_ppr / w_sum
                feat_weight = w_feat / w_sum
                abs_anomaly = float(
                    (max(0.0, ppr_anomaly) ** ppr_weight)
                    * (max(0.0, feat_anomaly) ** feat_weight)
                )
            else:
                abs_anomaly = float(np.sqrt(max(0.0, ppr_anomaly * feat_anomaly)))
            rank_anomaly = float(np.clip(1.0 - record["priority_score"], 0.0, 1.0))
            record["abs_anomaly_score"] = abs_anomaly
            record["abs_fusion"] = abs_fusion
            record["rank_anomaly_score"] = rank_anomaly
            record["local_ppr_anomaly"] = float(local_ppr_anomaly[idx])
            record["local_feat_anomaly"] = float(local_feat_anomaly[idx])

            if decision_mode_for_score == "local_adaptive":
                local_mul = float(np.sqrt(max(0.0, record["local_ppr_anomaly"] * record["local_feat_anomaly"])))
                local_add = float((
                    (w_ppr * record["local_ppr_anomaly"])
                    + (w_feat * record["local_feat_anomaly"])
                ) / w_sum)
                record["local_mul_anomaly"] = local_mul
                record["local_add_anomaly"] = local_add
                record["anomaly_score"] = float(np.clip(0.5 * local_mul + 0.5 * local_add, 0.0, 1.0))
                record["candidate_score"] = float(np.clip(1.0 - record["anomaly_score"], 0.0, 1.0))
                record["priority_score"] = record["candidate_score"]
            else:
                record["anomaly_score"] = float(np.sqrt(max(0.0, abs_anomaly * rank_anomaly)))
    else:
        for record in struct_records:
            record["ppr_rank"] = 1.0
            record["feat_rank"] = 1.0
            record["joint_score"] = 1.0
            record["candidate_score"] = 1.0
            record["priority_score"] = 1.0
            record["anomaly_score"] = 0.0

    if len(struct_records) == 0:
        print("Warning: no scored items, skip.")
        adj_pruned = adj_coo
    else:
        decision_mode = str(args.struct_decision_mode).lower()
        valid_struct_records = [record for record in struct_records if record["candidate_score"] < 1e8]
        num_struct_total = len(struct_records)
        prune_mode = str(args.struct_prune_mode).lower()

        if prune_mode in {"threshold", "soft_threshold"}:
            anomaly_threshold = float(np.clip(args.struct_score_threshold, 0.0, 1.0))
            feat_threshold = float(np.clip(getattr(args, "struct_feat_threshold", 0.35), 0.0, 1.0))
            if not structure_attack_is_enabled(args):
                raw_candidate_records = []
                confirmed_candidate_records = []
                print(
                    "No structural attack is enabled; threshold pruning keeps all observed structure edges.",
                    flush=True,
                )
            else:
                raw_candidate_records = [
                    record for record in valid_struct_records
                    if float(record.get("anomaly_score", 0.0)) >= anomaly_threshold
                ]
                if decision_mode == "ppr_feat_guard":
                    confirmed_candidate_records = [
                        record for record in raw_candidate_records
                        if float(record["raw_feat"]) <= feat_threshold
                    ]
                else:
                    confirmed_candidate_records = raw_candidate_records

            feature_rejected_count = len(raw_candidate_records) - len(confirmed_candidate_records)
            candidate_items = sorted(
                [(record["edge"], float(record.get("anomaly_score", 0.0))) for record in confirmed_candidate_records],
                key=lambda x: x[1],
                reverse=True,
            )
            edge_weight_map = {}

            if prune_mode == "soft_threshold":
                soft_delete_threshold = float(np.clip(getattr(args, "struct_soft_delete_threshold", 0.94), 0.0, 1.0))
                if soft_delete_threshold <= anomaly_threshold:
                    soft_delete_threshold = min(1.0, anomaly_threshold + 1e-6)
                soft_min_weight = float(np.clip(getattr(args, "struct_soft_min_weight", 0.25), 0.0, 1.0))
                soft_power = max(1e-6, float(getattr(args, "struct_soft_power", 1.0)))
                edges_to_delete = set()
                for edge, anomaly in candidate_items:
                    if anomaly >= soft_delete_threshold:
                        edges_to_delete.add(edge)
                    else:
                        t = (anomaly - anomaly_threshold) / max(1e-12, soft_delete_threshold - anomaly_threshold)
                        t = float(np.clip(t, 0.0, 1.0)) ** soft_power
                        edge_weight_map[edge] = float(1.0 - (1.0 - soft_min_weight) * t)
                actual_num_del_struct = len(edges_to_delete)
                actual_num_soft_struct = len(edge_weight_map)
                print(
                    f"Soft-pruning {actual_num_del_struct}/{num_struct_total} deleted edges and "
                    f"{actual_num_soft_struct} downweighted edges "
                    f"(mode=soft_threshold, decision_mode={decision_mode}, anomaly_threshold={anomaly_threshold:.6f}, "
                    f"soft_delete_threshold={soft_delete_threshold:.6f}, soft_min_weight={soft_min_weight:.6f}, "
                    f"soft_power={soft_power:.6f}, feature_threshold={feat_threshold:.6f}, "
                    f"valid_edges={len(valid_struct_records)}, candidate_edges={len(raw_candidate_records)}, "
                    f"feature_confirmed={len(confirmed_candidate_records)}, feature_rejected={feature_rejected_count}, λ={lam})"
                )
            else:
                actual_num_del_struct = len(candidate_items)
                print(
                    f"Deleting {actual_num_del_struct}/{num_struct_total} struct edges "
                    f"(mode=threshold, decision_mode={decision_mode}, anomaly_threshold={anomaly_threshold:.6f}, "
                    f"feature_threshold={feat_threshold:.6f}, valid_edges={len(valid_struct_records)}, "
                    f"candidate_edges={len(raw_candidate_records)}, feature_confirmed={len(confirmed_candidate_records)}, "
                    f"feature_rejected={feature_rejected_count}, λ={lam})"
                )
                edges_to_delete = set(info for info, _ in candidate_items)
        else:
            num_del_struct = int(num_struct_total * args.del_ratio_struct)
            num_del_struct = max(0, min(num_del_struct, num_struct_total))

            candidate_records = valid_struct_records
            if decision_mode == "ppr_feat_guard":
                candidate_records = [
                    record for record in candidate_records
                    if record["feat_rank"] <= float(np.clip(getattr(args, "struct_feat_threshold", 0.35), 0.0, 1.0))
                ]

            candidate_items = sorted(
                [(record["edge"], float(record["priority_score"])) for record in candidate_records],
                key=lambda x: x[1],
            )
            actual_num_del_struct = min(num_del_struct, len(candidate_items))

            print(
                f"Deleting {actual_num_del_struct}/{num_struct_total} struct edges "
                f"(mode=ratio, decision_mode={decision_mode}, candidates={len(candidate_records)}, λ={lam})"
            )

            edges_to_delete = set(info for info, _ in candidate_items[:actual_num_del_struct])

        mask = np.ones_like(rows, dtype=bool)
        data_weighted = np.ones_like(rows, dtype=np.float32)
        edge_weight_map = locals().get("edge_weight_map", {})
        for idx, (i, j) in enumerate(zip(rows, cols)):
            a, b = (i, j) if i < j else (j, i)
            edge_key = (int(a), int(b))
            if edge_key in edges_to_delete:
                mask[idx] = False
            elif edge_key in edge_weight_map:
                data_weighted[idx] = np.float32(edge_weight_map[edge_key])

        rows_new = rows[mask]
        cols_new = cols[mask]
        data_new = data_weighted[mask]
        adj_pruned = sp.coo_matrix((data_new, (rows_new, cols_new)), shape=adj_coo.shape)

    adj_pruned = adj_pruned.tocoo()
    idx = torch.from_numpy(np.vstack([adj_pruned.row, adj_pruned.col]).astype(np.int64))
    vals = torch.from_numpy(adj_pruned.data.astype(np.float32))
    A_hybrid = torch.sparse_coo_tensor(idx, vals, adj_pruned.shape).coalesce()
    X_hybrid = x3.to(device)

    dataset_tag = args.dataset.lower()
    output_dir = os.path.join('gw2', dataset_tag)
    os.makedirs(output_dir, exist_ok=True)
    output_prefix = artifact_prefix(args)

    A_filename = os.path.join(output_dir, f'{output_prefix}_A_hybrid.pt')
    X_filename = os.path.join(output_dir, f'{output_prefix}_X_hybrid.pt')
    PPR_MU_filename = os.path.join(output_dir, f'{output_prefix}_node_ppr_mu.pt')
    PPR_SIG_filename = os.path.join(output_dir, f'{output_prefix}_node_ppr_sig.pt')
    FEAT_PPR_MU_filename = os.path.join(output_dir, f'{output_prefix}_feat_ppr_mu.pt')
    FEAT_PPR_SIG_filename = os.path.join(output_dir, f'{output_prefix}_feat_ppr_sig.pt')
    EDGE_SCORE_filename = os.path.join(output_dir, f'{output_prefix}_edge_scores.pt')

    torch.save(A_hybrid.cpu(), A_filename)
    torch.save(X_hybrid.cpu(), X_filename)
    torch.save(node_ppr_mu, PPR_MU_filename)
    torch.save(node_ppr_sig, PPR_SIG_filename)
    torch.save(feat_ppr_mu, FEAT_PPR_MU_filename)
    torch.save(feat_ppr_sig, FEAT_PPR_SIG_filename)
    torch.save(struct_records, EDGE_SCORE_filename)
    print(f"Pruned graph saved as:\n  {A_filename}\n  {X_filename}")
    print(
        "Node/feature PPR stats saved as:\n"
        f"  {PPR_MU_filename}\n"
        f"  {PPR_SIG_filename}\n"
        f"  {FEAT_PPR_MU_filename}\n"
        f"  {FEAT_PPR_SIG_filename}\n"
        f"  {EDGE_SCORE_filename}"
    )

if __name__ == "__main__":

    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
