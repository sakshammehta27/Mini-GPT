"""
Generate text from a trained checkpoint.

Example:
    python generate.py --ckpt checkpoints/model.pt --prompt "ROMEO:" \
        --max_new_tokens 500 --temperature 0.8 --top_k 40
"""

import argparse
import os

import torch

from model import GPT
from tokenizer import BPETokenizer, CharTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/model.pt")
    p.add_argument("--tokenizer_path", type=str, default="checkpoints/tokenizer.json")
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--top_p", type=float, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    vocab_size = ckpt["vocab_size"]

    if cfg["tokenizer"] == "bpe" and os.path.exists(args.tokenizer_path):
        tok = BPETokenizer.load(args.tokenizer_path)
    else:
        raise RuntimeError(
            "char tokenizer can't be reloaded standalone without the original text; "
            "retrain with --tokenizer bpe for a reusable tokenizer, "
            "or run generation at the end of train.py in the same session."
        )

    model = GPT(
        vocab_size=vocab_size,
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        block_size=cfg["block_size"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if args.prompt:
        idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )[0].tolist()

    print(tok.decode(out))


if __name__ == "__main__":
    main()
