import os
import os.path as osp

import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix

try:
    from torch_geometric.utils import index_to_mask
except ImportError:
    def index_to_mask(index, size):
        mask = torch.zeros(size, dtype=torch.bool, device=index.device)
        mask[index] = True
        return mask

def _dense_feature_tensor(features):
    if sp.issparse(features):
        return torch.FloatTensor(np.asarray(features.todense(), dtype=np.float32))
    return torch.FloatTensor(np.asarray(features, dtype=np.float32))

def _load_deeprobust_dataset(dset, data_dir, setting, split_seed, normalize_features):

    if not hasattr(np, "int"):
        np.int = int

    from deeprobust.graph.data import Dataset
    from deeprobust.graph import utils as dr_utils

    requested_setting = str(setting).lower()
    if requested_setting != "nettack":
        raise ValueError(
            f"Unsupported DeepRobust setting: {setting}. "
            "This project uses only the DeepRobust nettack/metattack setting."
        )
    print(f"Loading {dset} from DeepRobust (setting={requested_setting}, seed={split_seed})...")
    dataset = Dataset(root=data_dir, name=dset, setting="nettack", seed=split_seed)

    features = dataset.features
    if normalize_features:
        features = dr_utils.normalize_feature(features)
        print("Feature matrix has been row-normalized by DeepRobust")

    x = _dense_feature_tensor(features)
    y = torch.LongTensor(np.asarray(dataset.labels, dtype=np.int64))
    edge_index, _ = from_scipy_sparse_matrix(dataset.adj)

    data = Data(x=x, y=y, edge_index=edge_index.long())
    data.num_nodes = int(dataset.adj.shape[0])
    train_idx = torch.LongTensor(np.asarray(dataset.idx_train, dtype=np.int64))
    val_idx = torch.LongTensor(np.asarray(dataset.idx_val, dtype=np.int64))
    test_idx = torch.LongTensor(np.asarray(dataset.idx_test, dtype=np.int64))
    print("Using DeepRobust nettack/metattack setting: largest connected component + stratified 10/10/80 split")

    data.train_mask = index_to_mask(train_idx, size=data.num_nodes)
    data.val_mask = index_to_mask(val_idx, size=data.num_nodes)
    data.test_mask = index_to_mask(test_idx, size=data.num_nodes)

    meta = {
        "num_classes": int(y.max().item()) + 1,
        "data_source": "deeprobust",
        "deeprobust_setting": requested_setting,
        "split_seed": split_seed,
    }
    return data, meta

def load_data(
    dset,
    normalize_features=0,
    data_dir=None,
    data_source="deeprobust",
    deeprobust_setting="nettack",
    split_seed=15,
):

    if data_dir is None:
        data_dir = osp.join(osp.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    dset = dset.lower()
    data_source = str(data_source).lower()
    deeprobust_setting = str(deeprobust_setting).lower()

    if data_source != "deeprobust" or dset not in {"cora", "citeseer", "pubmed", "acm"}:
        raise ValueError(
            f"Unsupported dataset/source: dataset={dset}, data_source={data_source}. "
            "This release supports the four paper datasets through DeepRobust."
        )
    data, meta = _load_deeprobust_dataset(
        dset=dset,
        data_dir=data_dir,
        setting=deeprobust_setting,
        split_seed=split_seed,
        normalize_features=bool(normalize_features),
    )

    num_features = data.x.size(1)
    non_zero_features = torch.count_nonzero(data.x).item()
    num_nodes = data.num_nodes
    sparsity = 1 - (non_zero_features / (num_nodes * num_features))
    print(f"\nNumber of nodes: {num_nodes}")
    print(f"Number of features: {num_features}")
    print(f"Total nonzero features: {non_zero_features}")
    print(f"Feature matrix sparsity: {sparsity:.6f}")
    print(f"Number of directed edge entries: {data.edge_index.size(1)}")

    print(f"\nTrain nodes count: {int(data.train_mask.sum().item())}")
    print(f"Validation nodes count: {int(data.val_mask.sum().item())}")
    print(f"Test nodes count: {int(data.test_mask.sum().item())}")
    return data, meta
