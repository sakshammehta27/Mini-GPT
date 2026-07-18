"""
Central place for hyperparameters. Two presets are provided:

  - "cpu_tiny": trains in a couple of minutes on a laptop CPU, useful for
    smoke-testing the whole pipeline.
  - "gpu_small": a still-small but more capable model meant for a free
    Colab GPU, roughly comparable to the "full finished code" cell in
    Karpathy's notebook, just organized into a real repo.

Override any field from the command line via train.py's argparse flags.
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    # data / tokenizer
    data_path: str = "data/input.txt"
    tokenizer: str = "bpe"          # "bpe" or "char"
    bpe_vocab_size: int = 512

    # model architecture
    block_size: int = 128           # max context length
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1

    # training
    batch_size: int = 32
    max_iters: int = 3000
    eval_interval: int = 250
    eval_iters: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # misc
    seed: int = 1337
    device: str = "cuda"  # falls back to cpu automatically in train.py
    out_dir: str = "checkpoints"


PRESETS = {
    "cpu_tiny": GPTConfig(
        tokenizer="char",
        block_size=64,
        n_embd=64,
        n_head=4,
        n_layer=4,
        dropout=0.0,
        batch_size=32,
        max_iters=1500,
        eval_interval=200,
        eval_iters=50,
        learning_rate=1e-3,
    ),
    "gpu_small": GPTConfig(
        tokenizer="bpe",
        bpe_vocab_size=512,
        block_size=256,
        n_embd=256,
        n_head=8,
        n_layer=6,
        dropout=0.1,
        batch_size=64,
        max_iters=5000,
        eval_interval=250,
        eval_iters=100,
        learning_rate=3e-4,
    ),
}
