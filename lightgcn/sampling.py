from typing import List, Set
import numpy as np
import torch
from torch import Tensor
from .model import LightGCNRecommender


class WowNegativeSampler:
    def __init__(
        self,
        seen_train: List[Set[int]],
        num_movies: int,
        movie_popularity: np.ndarray,
        pop_bias: float = 0.75,
        hard_neg_pool: int = 256,
    ):
        self.seen_train = seen_train
        self.num_movies = num_movies
        self.hard_neg_pool = hard_neg_pool

        pop = movie_popularity.astype(np.float64) + 1.0
        pop = pop ** (1.0 + 4.0 * pop_bias)
        self.pop_probs = pop / pop.sum()

    def sample_popular_unseen(self, user_id: int) -> int:
        while True:
            m = int(np.random.choice(self.num_movies, p=self.pop_probs))
            if m not in self.seen_train[user_id]:
                return m

    def sample_hard_negative(
        self,
        model: LightGCNRecommender,
        edge_index: Tensor,
        user_ids: Tensor,
        num_users: int,
        device: str,
    ) -> Tensor:
        model.eval()
        emb = model.get_embedding(edge_index)
        user_emb = emb[:num_users]
        movie_emb = emb[num_users:]

        hard_negs = []
        for u in user_ids.tolist():
            candidates = []
            while len(candidates) < self.hard_neg_pool:
                m = int(np.random.choice(self.num_movies, p=self.pop_probs))
                if m not in self.seen_train[u]:
                    candidates.append(m)

            cand = torch.tensor(candidates, device=device, dtype=torch.long)
            scores = (movie_emb[cand] @ user_emb[u].unsqueeze(-1)).squeeze()
            hard_negs.append(candidates[int(scores.argmax())])

        return torch.tensor(hard_negs, device=device, dtype=torch.long)
