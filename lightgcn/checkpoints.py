import os
from typing import Any, Dict, Optional
import torch


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_rng_state() -> Dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: Dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    cfg_dict: Dict[str, Any],
    metrics_history: Dict[str, Any],
    best_score: float,
    tag: str,
) -> None:
    ckpt = {
        "tag": tag,
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": cfg_dict,
        "metrics_history": metrics_history,
        "best_score": best_score,
        "rng_state": get_rng_state(),
        "torch_version": torch.__version__,
    }
    torch.save(ckpt, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if "rng_state" in ckpt:
        set_rng_state(ckpt["rng_state"])
    return ckpt

