"""
Train the mini-GPT model.

Examples:
    # quick CPU smoke test
    python train.py --preset cpu_tiny

    # fuller run on a Colab GPU
    python train.py --preset gpu_small

    # override individual fields
    python train.py --preset gpu_small --max_iters 8000 --data_path data/hindi.txt
"""

import argparse
import os
import time
import urllib.request
from dataclasses import asdict

import torch
import matplotlib.pyplot as plt

from config import GPTConfig, PRESETS
from model import GPT
from tokenizer import BPETokenizer, CharTokenizer

DEFAULT_DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=str, default="cpu_tiny", choices=list(PRESETS.keys()))
    # allow overriding any config field from the CLI
    for field, default in asdict(PRESETS["cpu_tiny"]).items():
        p.add_argument(f"--{field}", type=type(default), default=None)
    return p.parse_args()


def build_config(args):
    cfg = PRESETS[args.preset]
    overrides = {k: v for k, v in vars(args).items() if k != "preset" and v is not None}
    for k, v in overrides.items():
        setattr(cfg, k, v)
    if not torch.cuda.is_available():
        cfg.device = "cpu"
    return cfg


def ensure_data(path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"{path} not found locally, downloading tiny-shakespeare as a default dataset...")
    urllib.request.urlretrieve(DEFAULT_DATA_URL, path)


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, cfg.device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    args = parse_args()
    cfg = build_config(args)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    ensure_data(cfg.data_path)
    with open(cfg.data_path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"dataset: {cfg.data_path} ({len(text):,} characters)")

    # ---- tokenizer -------------------------------------------------- #
    if cfg.tokenizer == "bpe":
        tok = BPETokenizer()
        tok.train(text, vocab_size=cfg.bpe_vocab_size)
        tok.save(os.path.join(cfg.out_dir, "tokenizer.json"))
        vocab_size = tok.vocab_size
        data_ids = tok.encode(text)
    else:
        tok = CharTokenizer(text)
        vocab_size = tok.vocab_size
        data_ids = tok.encode(text)
    print(f"tokenizer: {cfg.tokenizer}, vocab_size = {vocab_size}")

    data = torch.tensor(data_ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    # ---- model -------------------------------------------------------- #
    model = GPT(
        vocab_size=vocab_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        block_size=cfg.block_size,
        dropout=cfg.dropout,
    ).to(cfg.device)
    print(f"model: {model.num_params()/1e6:.3f}M parameters, device = {cfg.device}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    history = {"iter": [], "train": [], "val": []}
    t0 = time.time()

    for it in range(cfg.max_iters):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg)
            elapsed = time.time() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| {elapsed:.1f}s")
            history["iter"].append(it)
            history["train"].append(losses["train"])
            history["val"].append(losses["val"])

        xb, yb = get_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    # ---- save checkpoint ----------------------------------------------- #
    ckpt_path = os.path.join(cfg.out_dir, "model.pt")
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(cfg),
            "vocab_size": vocab_size,
        },
        ckpt_path,
    )
    print(f"saved checkpoint to {ckpt_path}")

    # ---- loss curve plot ------------------------------------------------ #
    plt.figure(figsize=(6, 4))
    plt.plot(history["iter"], history["train"], label="train")
    plt.plot(history["iter"], history["val"], label="val")
    plt.xlabel("iteration")
    plt.ylabel("loss")
    plt.title(f"{args.preset}: training loss")
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(cfg.out_dir, "loss_curve.png")
    plt.savefig(plot_path)
    print(f"saved loss curve to {plot_path}")

    # ---- sample generation ----------------------------------------------- #
    context = torch.zeros((1, 1), dtype=torch.long, device=cfg.device)
    out_ids = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)[0].tolist()
    sample_text = tok.decode(out_ids)
    print("\n--- sample generation ---")
    print(sample_text)
    with open(os.path.join(cfg.out_dir, "sample.txt"), "w") as f:
        f.write(sample_text)


if __name__ == "__main__":
    main()
