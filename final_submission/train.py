"""Trainer. See RUNLOG.md for the sequence of changes from the mediocre
baseline to this version and what each one did to dev bpb.

    python train.py --data train_corpus.txt --steps 2000 --out ckpt.pt
"""
import argparse
import math
import time

import importlib

import torch

from model import GPT, Config

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(ids, block, batch, device):
    ix = torch.randint(len(ids) - block - 1, (batch,))
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


def lr_at(step, max_steps, base_lr, warmup_steps, min_lr_ratio=0.1):
    """Linear warmup, then cosine decay to min_lr_ratio * base_lr."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(progress, 1.0)
    coeff = 0.5 * (1 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * coeff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block_size", type=int, default=None, help="override model.Config.block_size")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=100)
    # architecture overrides, used only for controlled experiments in RUNLOG.md
    # (the defaults in model.Config are the actual final submission config)
    ap.add_argument("--n_layer", type=int, default=None)
    ap.add_argument("--n_head", type=int, default=None)
    ap.add_argument("--n_embd", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--tie_weights", type=int, default=None, choices=[0, 1])
    ap.add_argument("--tokenizer_module", default="tokenizer",
                     help="which tokenizer module to load(); used only for the "
                          "BPE-vs-byte ablation in RUNLOG.md, final config uses 'tokenizer'")
    args = ap.parse_args()
    tokenizer_mod = importlib.import_module(args.tokenizer_module)
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load()
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size}, {len(text.encode('utf-8'))/len(ids):.2f}x compression vs raw bytes)")

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    if args.block_size is not None:
        cfg.block_size = args.block_size
    if args.n_layer is not None:
        cfg.n_layer = args.n_layer
    if args.n_head is not None:
        cfg.n_head = args.n_head
    if args.n_embd is not None:
        cfg.n_embd = args.n_embd
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.tie_weights is not None:
        cfg.tie_weights = bool(args.tie_weights)
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params"

    # AdamW (decoupled weight decay) instead of the baseline's plain Adam;
    # weight decay only applied to matrices (2D+), not biases/LayerNorms/
    # embeddings, which is standard practice and avoids over-regularizing
    # the tiny bias/norm parameter groups.
    decay_params = [p for n_, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n_, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    model.train()
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step - 1, args.steps, args.lr, args.warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(ids, cfg.block_size, args.batch, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr {lr:.2e}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")

    torch.save({"model": model.state_dict(),
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
                "steps": args.steps,
                "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
