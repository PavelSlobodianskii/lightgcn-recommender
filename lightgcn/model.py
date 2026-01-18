import torch
from torch import Tensor
from torch_geometric.nn.models import LightGCN


class LightGCNRecommender(torch.nn.Module):
    def __init__(self, num_nodes: int, embedding_dim: int, num_layers: int):
        super().__init__()
        self.model = LightGCN(num_nodes, embedding_dim, num_layers)

    def forward(self, edge_index: Tensor, edge_label_index: Tensor) -> Tensor:
        return self.model(edge_index, edge_label_index)

    def get_embedding(self, edge_index: Tensor) -> Tensor:
        return self.model.get_embedding(edge_index)

    def bpr_loss(
        self,
        pos_rank: Tensor,
        neg_rank: Tensor,
        node_id: Tensor,
        lambda_reg: float,
    ) -> Tensor:
        return self.model.recommendation_loss(
            pos_rank, neg_rank, node_id, lambda_reg
        )

