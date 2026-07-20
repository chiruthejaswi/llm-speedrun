"""Byte-level BPE tokenizer, trained only on train_corpus.txt.

Why: the baseline byte tokenizer spends 2-3 tokens on every Devanagari
character (UTF-8 encodes it as 2-3 bytes), so at a fixed block_size the
model "sees" roughly a third as much real Hindi text as English text per
training example, and pays for it again at inference. BPE merges those
recurring multi-byte sequences (and common short words/subwords in both
languages) into single tokens, so the same block_size covers substantially
more source text.

Design:
  * Base vocabulary = the 256 raw bytes (ids 0-255). This is what makes
    encoding ARBITRARY UTF-8 (or even non-UTF-8) input safe: any byte that
    never appears in a learned merge just falls back to its own byte id.
  * `vocab_size - 256` merge rules are learned greedily (most frequent
    adjacent pair first), the standard BPE training loop, run on a sample
    drawn from train_corpus.txt only (see train_tokenizer.py for how the
    sample is built and how merges.json under this folder was produced).
  * decode() is an exact inverse of encode() by construction: every merged
    id expands (recursively, precomputed once) back to the same bytes it
    was created from, and byte ids decode to themselves. So
    decode(encode(text)) == text always, for any input string.

Interface (required by train.py / evaluate.py):
    load(path=None) -> tokenizer object with
        .encode(str) -> list[int]
        .decode(list[int]) -> str
        .vocab_size

Everything this needs (the learned merges) is stored in merges.json next to
this file and is loaded relative to __file__, so load() works with no
arguments and no internet access, from any working directory.
"""
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MERGES_PATH = os.path.join(_HERE, "merges.json")


def _apply_merge(ids, pair, new_id):
    """Merge every non-overlapping occurrence of `pair` in `ids` (a 1-D
    int64 numpy array) into `new_id`. Vectorized with numpy so this is fast
    enough to run over the full ~7MB corpus, not just a sample."""
    if len(ids) < 2:
        return ids
    a, b = pair
    matches = np.where((ids[:-1] == a) & (ids[1:] == b))[0]
    if len(matches) == 0:
        return ids
    keep = []
    prev = -10
    for m in matches.tolist():
        if m > prev + 1:  # skip matches that overlap a merge we just kept
            keep.append(m)
            prev = m
    keep = np.array(keep, dtype=np.int64)
    remove_mask = np.zeros(len(ids), dtype=bool)
    remove_mask[keep + 1] = True
    out = ids.copy()
    out[keep] = new_id
    return out[~remove_mask]


class BPETokenizer:
    def __init__(self, merges_in_order):
        """merges_in_order: list of [a, b, new_id], in the order they were
        learned during training. Order matters for encode()."""
        self.merges_in_order = [(int(a), int(b), int(nid)) for a, b, nid in merges_in_order]
        self.merge_rank = {(a, b): i for i, (a, b, nid) in enumerate(self.merges_in_order)}
        self.pair_to_id = {(a, b): nid for a, b, nid in self.merges_in_order}
        self.vocab_size = 256 + len(self.merges_in_order)

        # Precompute id -> raw bytes for O(1) decoding of any token id.
        id_to_bytes = {i: bytes([i]) for i in range(256)}
        for a, b, nid in self.merges_in_order:
            id_to_bytes[nid] = id_to_bytes[a] + id_to_bytes[b]
        self.id_to_bytes = id_to_bytes

    def encode(self, text):
        raw = text.encode("utf-8")
        if len(raw) == 0:
            return []
        ids = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        # Apply merges in the order they were learned. Every occurrence of
        # a given pair is merged in one vectorized pass; repeating this in
        # learned order reproduces the exact greedy BPE encoding.
        for a, b, nid in self.merges_in_order:
            if len(ids) < 2:
                break
            ids = _apply_merge(ids, (a, b), nid)
        return ids.tolist()

    def decode(self, ids):
        return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path=None):
        path = path or _DEFAULT_MERGES_PATH
        with open(path, "w") as f:
            json.dump({"type": "bpe", "merges": self.merges_in_order}, f)


def load(path=None):
    """Return the tokenizer used by train.py / evaluate.py. No arguments
    needed: merges.json lives next to this file. Falls back to a plain
    byte tokenizer (still fully lossless) if merges.json is missing, so
    this never breaks encoding of arbitrary UTF-8 text."""
    merges_path = path or _DEFAULT_MERGES_PATH
    if not os.path.exists(merges_path):
        return BPETokenizer(merges_in_order=[])
    with open(merges_path) as f:
        data = json.load(f)
    return BPETokenizer(data["merges"])
