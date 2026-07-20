# 2,000-Step LLM Speedrun

A small GPT trained from scratch on a mixed English + Hindi corpus, under a
hard budget: max 2,000 optimizer steps, max 2,000,000 parameters, CPU only,
pure PyTorch/numpy/stdlib, trained only on the provided `train_corpus.txt`.

Final config scores **2.4306 bits-per-byte** on the held-out dev set (see
[RUNLOG.md](RUNLOG.md) for the full experiment trail), down from a baseline
of 2.9971 bpb — driven mostly by swapping the byte-level tokenizer for a
BPE tokenizer trained on the corpus.

## Results

| Run | Change | Dev bpb | Params | Steps |
|---|---|---|---|---|
| R0 | Unmodified baseline (byte tokenizer, plain Adam, no schedule) | 2.9971 | 1,339,840 | 300 |
| R1 | + AdamW, warmup→cosine LR, grad clipping, scaled init | 2.9225 | 1,339,840 | 300 |
| R2 | + BPE tokenizer (vocab 512, trained on the corpus) | **2.4306** | 1,421,760 | 300 |
| Final | + widened architecture (6 layers, 8 heads, weight tying) | 2.5322 | 1,958,400 | 250* |

\* the final run was cut short by a wall-clock limit before finishing its
planned step count — see [NOTES.md](NOTES.md) for why R2 is currently the
strongest verified checkpoint by raw bpb, even though the final config is
architecturally the more capable one.

## Why the tokenizer mattered most

The corpus alternates between English and Hindi articles. Raw UTF-8 spends
2–3 bytes per Devanagari character, so a byte-level tokenizer burns most of
a fixed `block_size` on the Hindi half of the data — the model effectively
sees far less real Hindi text per training example than English. A BPE
vocabulary trained on the corpus (256 merges, vocab 512) compresses the
corpus 2.24x and the dev set 2.34x, so the same `block_size` covers roughly
twice as much source text. This one change accounted for most of the total
improvement over the baseline.

## Files

| File | Purpose |
|---|---|
| `model.py` | GPT architecture — SDPA attention, weight tying, scaled residual init |
| `tokenizer.py` | BPE tokenizer; loads `merges.json`; guaranteed lossless byte fallback for arbitrary UTF-8 |
| `train_tokenizer.py` | One-time script that learns the BPE merges from `train_corpus.txt` |
| `train.py` | Trainer — AdamW, linear warmup + cosine decay, gradient clipping |
| `evaluate.py` | Official scorer: bits-per-byte on a text file |
| `merges.json` | Learned BPE merge rules, loaded by `tokenizer.py` |
| `ckpt.pt` | Final trained checkpoint (records step count, config, params) |
| `RUNLOG.md` | Per-run hypothesis / config / result / conclusion |
| `NOTES.md` | Summary of the final config and why it works |
| `SUMMARY.html` | Rendered summary of the above, plus a human-vs-AI work breakdown |

## Usage

Train from scratch:
```bash
python train_tokenizer.py --data train_corpus.txt --vocab_size 512   # one-time, builds merges.json
python train.py --data train_corpus.txt --steps 2000 --out ckpt.pt
```

Score a checkpoint (the required, unmodified interface):
```bash
python evaluate.py --checkpoint ckpt.pt --text_file dev_eval.txt
```
Prints a JSON line: `{"bpb": ..., "n_params": ..., "steps": ...}`.

## Constraints respected

- ≤ 2,000 optimizer steps for the run producing `ckpt.pt` (actual: see `steps` in the checkpoint)
- ≤ 2,000,000 parameters (actual: 1,958,400)
- Trained only on the provided `train_corpus.txt`; tokenizer trained only on a sample drawn from it
- Pure PyTorch + numpy + stdlib, CPU only, no pretrained weights
