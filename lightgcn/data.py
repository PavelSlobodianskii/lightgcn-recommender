import os
from typing import List, Set, Dict
import torch
from torch import Tensor
from torch_geometric.datasets import MovieLens100K


def build_user_item_sets(
    user_idx: Tensor, item_idx: Tensor, num_users: int
) -> List[Set[int]]:
    out = [set() for _ in range(num_users)]
    for u, i in zip(user_idx.tolist(), item_idx.tolist()):
        out[u].add(i)
    return out


def load_movielens100k(root: str):
    dataset = MovieLens100K(root=root)
    data = dataset[0]

    train_edge = data["user", "rates", "movie"].edge_index
    test_edge = data["user", "rates", "movie"].edge_label_index

    train_u, train_m = train_edge
    test_u, test_m = test_edge

    num_users = data["user"].num_nodes
    num_movies = data["movie"].num_nodes

    titles = load_titles_from_u_item(dataset.raw_dir)

    return data, (train_u, train_m), (test_u, test_m), (num_users, num_movies), titles


def make_homogeneous_undirected_edge_index(
    train_u: Tensor, train_m: Tensor, num_users: int
) -> Tensor:
    m_global = train_m + num_users
    src = torch.cat([train_u, m_global], dim=0)
    dst = torch.cat([m_global, train_u], dim=0)
    return torch.stack([src, dst], dim=0)


def load_titles_from_u_item(raw_dir: str) -> Dict[int, str]:
    path = os.path.join(raw_dir, "u.item")
    titles = {}
    if not os.path.exists(path):
        return titles

    with open(path, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            titles[int(parts[0]) - 1] = parts[1]
    return titles
