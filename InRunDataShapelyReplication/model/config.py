from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelConfig:
    batch_size: int = 64
    block_size: int = 128
    max_iters: int = 4001
    eval_interval: int = 1000
    eval_iters: int = 100
    learning_rate: float = 1e-2
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_embd: int = 256
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.2

    def __post_init__(self):
        if self.n_head <= 0 or self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by a positive n_head")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")
