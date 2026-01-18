import os
from dataclasses import asdict
from typing import Dict, Any
import numpy as np
import torch
from torch.optim import Adam
from tqdm import tqdm

from .config import Config
from .seed import seed_everything
from .data import (
    load_movielens100k,
    make_homogeneous_undirected_edge_index,
    build_user_item_sets,
)
from .model import LightGCNRecommender
from .evaluate import evaluate
from .sampling import WowNegativeSampler
from .checkpoints import ensure_dir, save_checkpoint


def infonce_loss(user_emb, pos_emb, neg_emb, temperature):
    pos = (user_emb * pos_emb).sum(dim=1, keepdim=True)
    neg = (user_emb * neg_emb).sum(dim=1, keepdim=True)
    logits = torch.cat([pos, neg], dim=1) / temperature
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def main():
    cfg = Config()
    seed_everything(cfg.seed)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    ensure_dir(cfg.checkpoint_dir)

    _, (train_u, train_m), (test_u, test_m), (num_users, num_movies), _ = load_movielens100k(cfg.root)

    edge_index = make_homogeneous_undirected_edge_index(train_u, train_m, num_users).to(device)

    seen_train = build_user_item_sets(train_u, train_m, num_users)
    gt_test = build_user_item_sets(test_u, test_m, num_users)

    pop = np.bincount(train_m.numpy(), minlength=num_movies)
    sampler = WowNegativeSampler(seen_train, num_movies, pop)

    model = LightGCNRecommender(
        num_nodes=num_users + num_movies,
        embedding_dim=cfg.embedding_dim,
        num_layers=cfg.num_layers
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    best_ndcg = -1.0
    bad_epochs = 0

    metrics: Dict[str, Any] = {"loss": [], "ndcg": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for i in tqdm(
            range(0, train_u.size(0), cfg.batch_size),
            desc=f"Epoch {epoch:02d}",
            ncols=110
        ):
            u = train_u[i:i+cfg.batch_size].to(device)
            m_pos = train_m[i:i+cfg.batch_size].to(device)

            if epoch < cfg.hard_neg_start_epoch:
                m_neg = torch.tensor(
                    [sampler.sample_popular_unseen(int(x)) for x in u.tolist()],
                    device=device
                )
            else:
                m_neg = sampler.sample_hard_negative(
                    model, edge_index, u, num_users, device
                )

            pos_g = m_pos + num_users
            neg_g = m_neg + num_users

            pos_rank = model(edge_index, torch.stack([u, pos_g]))
            neg_rank = model(edge_index, torch.stack([u, neg_g]))

            loss_bpr = model.bpr_loss(pos_rank, neg_rank, u, cfg.lambda_reg)

            emb = model.get_embedding(edge_index)
            loss_nce = infonce_loss(
                emb[u], emb[pos_g], emb[neg_g], cfg.temperature
            )

            loss = cfg.w_bpr * loss_bpr + cfg.w_infonce * loss_nce

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        _, ndcg = evaluate(
            model, edge_index,
            seen_train, gt_test,
            num_users, num_movies,
            cfg.eval_k, device
        )

        metrics["loss"].append(total_loss)
        metrics["ndcg"].append(ndcg)

        print(f"Epoch {epoch:02d} | Loss={total_loss:.4f} | NDCG@{cfg.eval_k}={ndcg:.4f}")

        improved = ndcg > best_ndcg + cfg.early_min_delta

        if improved:
            best_ndcg = ndcg
            bad_epochs = 0
            save_checkpoint(
                os.path.join(cfg.checkpoint_dir, "best.tar"),
                model, optimizer, epoch,
                asdict(cfg), metrics, best_ndcg, "best"
            )
        else:
            bad_epochs += 1

        if bad_epochs >= cfg.early_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    print("Training finished.")
    print(f"Best NDCG@{cfg.eval_k}: {best_ndcg:.4f}")


if __name__ == "__main__":
    main()

