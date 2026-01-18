import argparse
import torch

from .data import (
    load_movielens100k,
    make_homogeneous_undirected_edge_index,
    build_user_item_sets,
)
from .model import LightGCNRecommender
from .checkpoints import load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default="./data")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--user_id", type=int, required=True)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    # Robust device selection
    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load data
    data, (train_u, train_m), _, (num_users, num_movies), titles = load_movielens100k(args.root)

    edge_index = make_homogeneous_undirected_edge_index(
        train_u, train_m, num_users=num_users
    ).to(device)

    seen_train = build_user_item_sets(train_u, train_m, num_users=num_users)

    # Load checkpoint (on CPU for cfg inspection)
    dummy_model = LightGCNRecommender(
        num_nodes=num_users + num_movies,
        embedding_dim=64,
        num_layers=3,
    )

    ckpt = load_checkpoint(args.ckpt, dummy_model)
    cfg = ckpt.get("cfg", {})

    # Rebuild model exactly as trained
    model = LightGCNRecommender(
        num_nodes=num_users + num_movies,
        embedding_dim=int(cfg.get("embedding_dim", 64)),
        num_layers=int(cfg.get("num_layers", 3)),
    ).to(device)

    load_checkpoint(args.ckpt, model)
    model.eval()

    u = args.user_id
    if u < 0 or u >= num_users:
        raise ValueError(f"user_id must be in [0, {num_users - 1}]")

    emb = model.get_embedding(edge_index=edge_index)
    user_emb = emb[u]                  # [D]
    movie_emb = emb[num_users:]        # [M, D]

    scores = (movie_emb @ user_emb).detach()

    # Mask training interactions
    if seen_train[u]:
        scores[list(seen_train[u])] = -1e9

    topk_scores, topk_idx = torch.topk(scores, k=args.topk)
    topk_scores = topk_scores.cpu()
    topk_idx = topk_idx.cpu()

    print(f"\nTop-{args.topk} recommendations for user {u}:\n")
    for rank, (mid, sc) in enumerate(zip(topk_idx.tolist(), topk_scores.tolist()), start=1):
        title = titles.get(mid, f"(title not found) movie_id={mid}")
        print(f"{rank:02d}. {title} | score={sc:.4f}")


if __name__ == "__main__":
    main()


