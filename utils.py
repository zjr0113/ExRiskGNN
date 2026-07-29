import random

import numpy as np
import torch


def setup_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    return correct.sum() / len(labels)


def normalize_adj_torch(adj):
    if adj.is_sparse:
        adj = adj.coalesce()
        idx = adj.indices()
        vals = adj.values().float()
        n = adj.size(0)
        deg = torch.zeros(n, dtype=vals.dtype, device=vals.device)
        deg.scatter_add_(0, idx[0], vals)
        deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
        norm_vals = deg_inv_sqrt[idx[0]] * vals * deg_inv_sqrt[idx[1]]
        return torch.sparse_coo_tensor(idx, norm_vals, adj.shape, device=vals.device).coalesce()

    adj = adj.float()
    deg = adj.sum(dim=1)
    deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
