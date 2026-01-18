from typing import List, Set
import numpy as np
import torch
from torch import Tensor


def recall_at_k(topk: Tensor, gt: List[Set[int]], k: int) -> float:
    hits = 0.0
    total = 0.0
    for u in range(topk.size(0)):
        if not gt[u]:
            continue
        rec = set(topk[u, :k].tolist())
        hits += len(rec & gt[u])
        total += 1.0
    return hits / max(total, 1.0)


def ndcg_at_k(topk: Tensor, gt: List[Set[int]], k: int) -> float:
    def dcg(rel):
        return sum(r / np.log2(i + 2) for i, r in enumerate(rel))

    vals = []
    for u in range(topk.size(0)):
        if not gt[u]:
            continue
        rec = topk[u, :k].tolist()
        rel = [1 if m in gt[u] else 0 for m in rec]
        idcg = dcg([1] * min(len(gt[u]), k))
        vals.append(dcg(rel) / idcg if idcg > 0 else 0.0)
    return float(np.mean(vals)) if vals else 0.0
