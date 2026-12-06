"""Pure-JAX training pipeline for NanoPHOTON and matched NanoVanilla baselines."""

from .checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from .data import TokenDataset, encode_text_file_to_bin, load_tokenizer, prepare_tinystories, train_bpe_tokenizer
from .optim import (
    AdamWState,
    adamw_update,
    clip_by_global_norm,
    cosine_warmup_lr,
    global_grad_norm,
    init_adamw,
)
from .train import estimate_train_flops_per_token, main, train_model

__all__ = [
    "AdamWState",
    "TokenDataset",
    "adamw_update",
    "clip_by_global_norm",
    "cosine_warmup_lr",
    "encode_text_file_to_bin",
    "estimate_train_flops_per_token",
    "find_latest_checkpoint",
    "global_grad_norm",
    "init_adamw",
    "load_checkpoint",
    "load_tokenizer",
    "main",
    "prepare_tinystories",
    "save_checkpoint",
    "train_bpe_tokenizer",
    "train_model",
]
