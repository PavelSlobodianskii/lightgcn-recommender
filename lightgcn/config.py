from dataclasses import dataclass

@dataclass
class Config:
    # Data
    root: str = "./data"

    # Model (↑ capacity)
    embedding_dim: int = 128
    num_layers: int = 3

    # Training (smoother)
    lr: float = 5e-4
    weight_decay: float = 1e-4
    epochs: int = 50
    batch_size: int = 4096

    # Loss (less aggressive contrastive)
    lambda_reg: float = 1e-4
    w_bpr: float = 1.0
    w_infonce: float = 0.05
    temperature: float = 0.2

    # Negative sampling (stability)
    hard_neg_pool: int = 256
    pop_bias: float = 0.75
    hard_neg_start_epoch: int = 5

    # Evaluation
    eval_k: int = 20

    # Early stopping (ENABLED)
    early_patience: int = 4
    early_min_delta: float = 1e-4

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every: int = 5

    # System
    device: str = "cuda"
    seed: int = 42



