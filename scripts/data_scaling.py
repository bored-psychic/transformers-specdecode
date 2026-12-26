"""Held-out tau against the number of distillation sequences, with the same number of training steps each.

Subsets are nested (first n training records, which are interleaved by domain). Nothing is saved over the
main adapters. Results are appended per run, so an interrupted sweep continues.
"""
import argparse
import json
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from heal_pruned_drafter import collate, distill_loss, teacher_cache
from specdecode.frspec import PrunedLMHead
from specdecode.pruned import build_drafter
from specdecode.utils import DATA_PATH, ROOT, VOCAB_PATH, clear_mlx_cache, load_records, split_records


def held_out(model, head, items, vocab_np):
    """Top-1 agreement over all sequences, and per-sequence tau at K=4 and K=7 on the greedy ones."""
    hits = total = 0
    taus = {4: [], 7: []}
    for i in items:
        h = model.model(mx.array(i["ids"][None]))[0, i["start"]:]
        hit = vocab_np[np.array(mx.argmax(head(h), axis=-1))] == i["label"]
        hits, total = hits + int(hit.sum()), total + len(hit)
        if i["greedy"]:
            for k in taus:
                run = np.stack([hit[j:len(hit) - k + j] for j in range(k)])
                taus[k].append(float((1 + np.cumprod(run, axis=0).sum(0)).mean()))
    return {"top1": hits / total, "tau4": float(np.mean(taus[4])), "tau7": float(np.mean(taus[7])), "tau4_per_seq": taus[4]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depths", type=int, nargs="+", default=[20, 28])
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 405])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mx.set_cache_limit(1 << 30)

    vocab_np = np.load(VOCAB_PATH)
    vocab = mx.array(vocab_np)
    to_sub = np.full(200000, -1, np.int32)
    to_sub[vocab_np] = np.arange(len(vocab_np))
    train_r, val_r = split_records(load_records(DATA_PATH))
    train = teacher_cache(train_r, vocab, ROOT / "checkpoints" / "teacher_top64_train.safetensors")
    val = teacher_cache(val_r, vocab, ROOT / "checkpoints" / "teacher_top64_val.safetensors")
    path = ROOT / "results" / "data_scaling.jsonl"
    done = {(r["depth"], r["size"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()

    for depth in args.depths:
        for size in args.sizes:
            if (depth, size, args.seed) in done:
                continue
            t0 = time.time()
            mx.random.seed(args.seed)
            rng = np.random.default_rng(args.seed)
            model = build_drafter(depth, lora=True)
            head = PrunedLMHead(model, vocab)
            sched = optim.join_schedules([optim.linear_schedule(0, args.lr, 30),
                                          optim.cosine_decay(args.lr, args.steps - 30, 1e-5)], [30])
            opt = optim.AdamW(sched, weight_decay=0.01)
            grad_fn = nn.value_and_grad(model, distill_loss(head))
            curve, losses, order = [{"step": 0, **held_out(model, head, val, vocab_np)}], [], []
            for step in range(1, args.steps + 1):
                if len(order) < args.batch_size:
                    order = list(rng.permutation(size))
                batch, order = order[:args.batch_size], order[args.batch_size:]
                loss, grads = grad_fn(model, *collate([train[i] for i in batch], to_sub))
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                mx.eval(loss, model.trainable_parameters(), opt.state)
                losses.append(loss.item())
                if step % args.eval_every == 0:
                    curve.append({"step": step, "loss": float(np.mean(losses[-args.eval_every:])), **held_out(model, head, val, vocab_np)})
            best = max(curve, key=lambda c: c["tau4"])
            with open(path, "a") as f:
                f.write(json.dumps({"depth": depth, "size": size, "seed": args.seed, "args": vars(args), "curve": curve}) + "\n")
            print(f"{depth}L n={size:3d}: start {curve[0]['tau4']:.2f}  best tau4 {best['tau4']:.3f} (step {best['step']})  "
                  f"final {curve[-1]['tau4']:.3f}  tau7 {best['tau7']:.2f}  top1 {best['top1']*100:.1f}%  "
                  f"train loss {curve[-1]['loss']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
            del model, head, opt, grad_fn
            clear_mlx_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
