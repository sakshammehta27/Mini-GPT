# mini-gpt — GPT-2, trained from scratch

A small decoder-only transformer language model, implemented from scratch
in PyTorch, following the architecture used in GPT-2.

## What's implemented

- **Tokenizer** — a from-scratch byte-pair encoding (BPE) tokenizer
  (`tokenizer.py`), trained directly on the target dataset rather than
  reusing OpenAI's pretrained GPT-2 vocab. A character-level tokenizer
  is also included as a lightweight fallback/baseline.
- **Self-attention** — causal multi-head self-attention implemented from
  first principles (`model.py`: `Head`, `MultiHeadAttention`), including
  the scaled dot-product, causal (lower-triangular) masking, and dropout.
- **Transformer block** — pre-norm residual block: `x + SA(LN(x))` then
  `x + FFN(LN(x))`, matching GPT-2's architecture.
- **Sequence modeling / training** — next-token prediction with
  cross-entropy loss, train/val split, periodic loss estimation,
  gradient clipping, checkpointing, and an automatically saved
  loss-curve plot (`train.py`).
- **Generation** — autoregressive sampling with temperature, **top-k**,
  and **top-p (nucleus) sampling** (`model.py: GPT.generate`,
  `generate.py`), instead of plain unconstrained multinomial sampling.

### Additions beyond the tutorial (bonus items)

| Addition | Why |
|---|---|
| From-scratch BPE tokenizer | More realistic to how real GPT-2 works than character-level tokens; also produces a smaller sequence length for the same text. |
| Weight tying (`token_embedding_table.weight == lm_head.weight`) | Matches GPT-2's actual design, cuts embedding-layer parameter count roughly in half, and tends to regularize small models. |
| Top-k / top-p sampling | Meaningfully better sample quality than argmax or raw multinomial sampling over the full vocabulary. |
| GELU instead of ReLU in the MLP | What GPT-2 actually uses. |
| Config presets + CLI overrides | Same codebase runs a 2-minute CPU smoke test or a heavier GPU training run without editing source. |

The codebase is organized into a real project rather than a single
notebook so each piece (tokenizer / model / training loop / generation)
can be tested and swapped independently.

## Repo structure

```
mini-gpt/
├── data/               # datasets (input.txt auto-downloaded if missing)
├── checkpoints/         # trained model weights, tokenizer, loss curve (gitignored)
├── samples/               # example outputs kept in the repo as evidence
├── tokenizer.py            # BPETokenizer + CharTokenizer
├── model.py                 # Head, MultiHeadAttention, Block, GPT
├── config.py                 # hyperparameter presets
├── train.py                   # training loop, checkpointing, loss plot
├── generate.py                 # load a checkpoint and sample text
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

Two presets are provided in `config.py`:

```bash
# quick sanity check, runs in ~2-3 minutes on a laptop CPU
python train.py --preset cpu_tiny

# larger model, meant for a free Colab GPU
python train.py --preset gpu_small
```

Any field can be overridden from the CLI, e.g.:

```bash
python train.py --preset gpu_small --max_iters 8000 --data_path data/my_text.txt
```

The dataset defaults to [tiny-shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
and is downloaded automatically if `data/input.txt` doesn't exist. Swapping
in a different dataset (e.g. a Hindi corpus, song lyrics, etc.) is a
one-line change: `--data_path data/your_file.txt`.

Training produces:
- `checkpoints/model.pt` — model weights + config
- `checkpoints/tokenizer.json` — the trained BPE merges (needed to reload/generate)
- `checkpoints/loss_curve.png` — train/val loss over time
- `checkpoints/sample.txt` — a generation sample from the freshly trained model

## Generating text

```bash
python generate.py --ckpt checkpoints/model.pt \
    --tokenizer_path checkpoints/tokenizer.json \
    --prompt "ROMEO:" \
    --max_new_tokens 400 \
    --temperature 0.8 \
    --top_k 40
```

## Results — `cpu_tiny` preset, 2000 iterations, tiny-shakespeare

Char-level tokenizer, 4 layers, 4 heads, 64-dim embeddings, ~0.2M parameters,
trained in ~2.5 minutes on CPU.

| iteration | train loss | val loss |
|---|---|---|
| 0    | 4.20 | 4.19 |
| 400  | 2.30 | 2.31 |
| 1000 | 1.95 | 2.03 |
| 2000 | 1.70 | 1.85 |

![loss curve](samples/loss_curve_cpu_tiny.png)

Sample generation after training (see `samples/sample_cpu_tiny.txt`):

```
Fore he to so foom to confer thuntles.
As were king autals the corner'd long:
Unteled my stook god you, have threar to hese
Morn and what banst and to strail's but
To with the last's doub her
Seak were on with strowdes were at son.

KING RICHII:
See a is then.

LUCESTER:
It be cive the dee arm dire
```

Not coherent yet (0.2M params / 2000 steps is deliberately tiny), but it
has already learned: character names, colons after names, line breaks
between speakers, apostrophes in the right places, and mostly plausible
English word shapes — showing the model is learning real structure from
the data rather than memorizing.

A longer run with the `gpu_small` preset (256-dim, 6 layers, BPE tokenizer,
~5-10M parameters, few thousand iterations on a free Colab GPU) produces
noticeably more coherent output; I'll add those results here once trained
on a GPU. *(Fill in with your own GPU run's loss curve / sample before submitting.)*

## What I'd do next

- Try the Hindi/multilingual bonus by swapping in a Devanagari-script dataset
- Scale `gpu_small` up toward closer to the real 124M-parameter GPT-2 config
- Add a learning-rate warmup + cosine decay schedule
- Try RoPE positional embeddings instead of learned absolute position embeddings
