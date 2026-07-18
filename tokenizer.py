"""
A minimal, from-scratch Byte-Pair Encoding (BPE) tokenizer.

This is a simplified version of the algorithm GPT-2 actually uses
(no regex pre-splitting, operates directly on raw bytes), written to be
readable rather than maximally fast. It is trained on our own dataset,
so the vocabulary is tailored to it instead of relying on OpenAI's
pretrained GPT-2 vocab.

Usage:
    tok = BPETokenizer()
    tok.train(text, vocab_size=512)
    ids = tok.encode("hello world")
    text = tok.decode(ids)
    tok.save("tokenizer.json")
    tok2 = BPETokenizer.load("tokenizer.json")
"""

import json
from collections import Counter


class BPETokenizer:
    def __init__(self):
        # id -> bytes object for that token
        self.vocab = {i: bytes([i]) for i in range(256)}
        # (id1, id2) -> merged_id, in the order they were learned
        self.merges = {}

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self, text: str, vocab_size: int = 512, verbose: bool = False):
        assert vocab_size >= 256, "vocab_size must be at least 256 (raw bytes)"
        num_merges = vocab_size - 256

        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            pair_counts = self._get_pair_counts(ids)
            if not pair_counts:
                break
            top_pair = max(pair_counts, key=pair_counts.get)
            new_id = 256 + i
            ids = self._merge(ids, top_pair, new_id)
            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]
            if verbose:
                print(f"merge {i+1}/{num_merges}: {top_pair} -> {new_id} "
                      f"({self.vocab[new_id]}) had {pair_counts[top_pair]} occurrences")

        return ids  # encoded training text, handy for sanity checks

    @staticmethod
    def _get_pair_counts(ids):
        counts = Counter()
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += 1
        return counts

    @staticmethod
    def _merge(ids, pair, new_id):
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    # ------------------------------------------------------------------ #
    # Encode / decode
    # ------------------------------------------------------------------ #
    def encode(self, text: str):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pair_counts = self._get_pair_counts(ids)
            # pick the pair that was merged earliest during training
            pair = min(pair_counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        b = b"".join(self.vocab[i] for i in ids)
        return b.decode("utf-8", errors="replace")

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        data = {
            "merges": {f"{a},{b}": v for (a, b), v in self.merges.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            data = json.load(f)
        tok = cls()
        for key, v in data["merges"].items():
            a, b = map(int, key.split(","))
            tok.merges[(a, b)] = v
            tok.vocab[v] = tok.vocab[a] + tok.vocab[b]
        return tok


class CharTokenizer:
    """Fallback / baseline character-level tokenizer (what the original
    Karpathy tutorial uses). Kept here so you can A/B against BPE."""

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    # quick smoke test
    sample = "First Citizen: Before we proceed any further, hear me speak, speak, speak."
    tok = BPETokenizer()
    tok.train(sample, vocab_size=280, verbose=True)
    ids = tok.encode(sample)
    print("original chars:", len(sample))
    print("encoded tokens:", len(ids))
    assert tok.decode(ids) == sample
    print("round-trip OK, vocab_size =", tok.vocab_size)
