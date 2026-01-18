from typing import List, Set, Tuple
import torch
from torch import Tensor
from .metrics import recall_at_k, ndcg_at_k
from .model import LightGCNRecommender


@torch.no_grad()
def evaluate(
    model: LightGCNRecommender,
    edge_index: Tensor,
    seen_train: List[Set[int]],
    gt_test: List[Set[int]],
    num_users: int,
    num_movies: int,
    k: int,
    device: str,
) -> Tuple[float, float]:
    model.eval()

    emb = model.get_embedding(edge_index)
    user_emb = emb[:num_users]
    movie_emb = emb[num_users:]

    scores = user_emb @ movie_emb.t()

    for u in range(num_users):
        if seen_train[u]:
            scores[u, list(seen_train[u])] = -1e9

    topk = torch.topk(scores, k=k, dim=1).indices.cpu()

    rec = recall_at_k(topk, gt_test, k)
    ndcg = ndcg_at_k(topk, gt_test, k)
    return rec, ndcg


