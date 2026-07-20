"""One-time tokenizer training. Learns byte-pair merges from
train_corpus.txt ONLY and writes merges.json next to tokenizer.py.

This is separate from train.py's optimizer-step budget -- it doesn't touch
the model at all, it just builds the vocabulary the model will later train
on. Run once:

    python train_tokenizer.py --data train_corpus.txt --vocab_size 512

Sampling: BPE training (the "find the most frequent pair, merge it,
repeat" loop) is O(sample_size) per merge, so training on the full ~7.3MB
corpus would be slow for little benefit. Instead we sample ~1MB spread
evenly across the file (not just the first chunk) so the sample still
contains a representative mix of the English and Hindi sections -- the
corpus alternates between English and Hindi articles rather than being two
big halves, so even sampling captures both scripts. The sample is drawn
exclusively from train_corpus.txt, satisfying the "trained only on the
provided corpus" rule.
"""
import argparse
import json
import time

import numpy as np

from tokenizer import _apply_merge, _DEFAULT_MERGES_PATH


def sample_corpus(path, n_chunks=24, chunk_size=45000):
    data = open(path, "rb").read()
    n = len(data)
    step = n // n_chunks
    chunks = [data[i * step: i * step + chunk_size] for i in range(n_chunks)]
    return b"".join(chunks)


def train_bpe(sample_bytes, num_merges, pair_encode_base=100_000):
    ids = np.frombuffer(sample_bytes, dtype=np.uint8).astype(np.int64)
    merges = []
    vocab_size = 256
    t0 = time.time()
    for m in range(num_merges):
        if len(ids) < 2:
            break
        # Encode each adjacent pair (a, b) as a single int a*base + b so we
        # can count pair frequencies with np.bincount instead of a slow
        # per-element Python loop.
        encoded = ids[:-1] * pair_encode_base + ids[1:]
        counts = np.bincount(encoded)
        best_code = int(counts.argmax())
        a, b = divmod(best_code, pair_encode_base)
        new_id = vocab_size
        ids = _apply_merge(ids, (a, b), new_id)
        merges.append((int(a), int(b), new_id))
        vocab_size += 1
        if m % 32 == 0 or m == num_merges - 1:
            print(f"merge {m:4d}  pair=({a},{b})  count={int(counts[best_code])}  "
                  f"seq_len={len(ids)}  elapsed={time.time()-t0:.1f}s")
    return merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=512)
    ap.add_argument("--out", default=_DEFAULT_MERGES_PATH)
    args = ap.parse_args()

    sample = sample_corpus(args.data)
    print(f"training sample: {len(sample):,} bytes (drawn from {args.data})")
    num_merges = args.vocab_size - 256
    assert num_merges > 0, "vocab_size must be > 256"
    merges = train_bpe(sample, num_merges)

    with open(args.out, "w") as f:
        json.dump({"type": "bpe", "merges": merges}, f)
    print(f"saved {len(merges)} merges -> {args.out}  (final vocab_size={256+len(merges)})")


if __name__ == "__main__":
    main()
