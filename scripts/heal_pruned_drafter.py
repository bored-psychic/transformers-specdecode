"""Heals depth-pruned Qwen3-0.6B drafters with quantization-aware LoRA, distilling Qwen3-4B on the project's own sequences."""
import argparse
import json
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load

from specdecode.frspec import PrunedLMHead
from specdecode.pruned import adapter_path, build_drafter, fuse, kept_layers
from specdecode.utils import (DATA_PATH, ROOT, TARGET_MODEL, VOCAB_PATH, clear_mlx_cache, load_records,
                              split_records)

TOPK = 64
PAD = 8


def teacher_cache(records, vocab, path):
    """Per sequence: input ids, first scored position, the target's top-64 16K-vocab probabilities and argmax.
    Saved to disk (gitignored) because the pass over all sequences takes about 10 minutes."""
    if path.exists():
        flat = mx.load(str(path))
        return [{**{f: np.array(flat[f"{i}.{f}"]) for f in ("ids", "idx", "p", "label")},
                 "start": len(r["prompt_ids"]) - 1, "greedy": r["temp"] == 0.0} for i, r in enumerate(records)]
    target, _ = load(TARGET_MODEL)
    head = PrunedLMHead(target, vocab)
    full = target.model.embed_tokens.as_linear
    out = []
    for r in records:
        ids = r["prompt_ids"] + r["gen_ids"]
        s = len(r["prompt_ids"]) - 1
        h = target.model(mx.array([ids[:-1]]))[0, s:]
        logp = nn.log_softmax(head(h).astype(mx.float32), axis=-1)
        idx = mx.argpartition(-logp, TOPK, axis=-1)[:, :TOPK]
        p = mx.exp(mx.take_along_axis(logp, idx, axis=-1))
        label = mx.argmax(full(h), axis=-1)
        mx.eval(idx, p, label)
        if len(out) % 100 == 0:
            print(f"  teacher {len(out)}/{len(records)}  active {mx.get_active_memory()/1e9:.2f} GB", flush=True)
        out.append({"ids": np.array(ids[:-1]), "start": s, "idx": np.array(idx), "p": np.array(p),
                    "label": np.array(label), "greedy": r["temp"] == 0.0})
    mx.save_safetensors(str(path), {f"{i}.{f}": mx.array(o[f]) for i, o in enumerate(out)
                                    for f in ("ids", "idx", "p", "label")})
    del target, head, full
    clear_mlx_cache()
    return out


def collate(items, to_sub):
    t = max(len(i["ids"]) for i in items)
    t = (t + PAD - 1) // PAD * PAD
    b = len(items)
    ids, mask = np.zeros((b, t), np.int32), np.zeros((b, t), np.float32)
    idx, p = np.zeros((b, t, TOPK), np.int32), np.zeros((b, t, TOPK), np.float32)
    lab = np.zeros((b, t), np.int32)
    for j, i in enumerate(items):
        n, s = len(i["ids"]), i["start"]
        ids[j, :n], idx[j, s:n], p[j, s:n], lab[j, s:n], mask[j, s:n] = i["ids"], i["idx"], i["p"], to_sub[i["label"]], 1
    return [mx.array(a) for a in (ids, idx, p, lab, mask)]


def distill_loss(head):
    """Soft cross-entropy to the target's top-64 distribution plus 0.25 x cross-entropy to its argmax."""
    def loss_fn(m, ids, idx, p, lab, mask):
        logp = nn.log_softmax(head(m.model(ids)).astype(mx.float32), axis=-1)
        soft = -(p * mx.take_along_axis(logp, idx, axis=-1)).sum(-1)
        ok = mask * (lab >= 0)
        hard = -mx.take_along_axis(logp, mx.maximum(lab, 0)[..., None], axis=-1)[..., 0]
        return (soft * mask).sum() / mask.sum() + 0.25 * (hard * ok).sum() / ok.sum()
    return loss_fn


def evaluate(model, head, items, vocab_np, k=7):
    """Top-1 agreement, and tau on greedy sequences. An accepted prefix equals the greedy text, so
    run lengths of teacher-forced hits give the exact tau at each start position."""
    hits = total = 0
    taus = {4: [], 7: []}
    for i in items:
        h = model.model(mx.array(i["ids"][None]))[0, i["start"]:]
        hit = vocab_np[np.array(mx.argmax(head(h), axis=-1))] == i["label"]
        hits, total = hits + hit.sum(), total + len(hit)
        if i["greedy"]:
            for kk in taus:
                run = np.stack([hit[j:len(hit) - kk + j] for j in range(kk)])
                taus[kk].append(1 + np.cumprod(run, axis=0).sum(0))
    return {"top1": float(hits / total), **{f"tau{kk}": float(np.concatenate(v).mean()) for kk, v in taus.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depths", type=int, nargs="+", default=[28, 24, 20, 16])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop early (smoke test)")
    args = ap.parse_args()
    mx.set_cache_limit(1 << 30)  # varying sequence lengths otherwise grow the buffer cache into swap

    vocab_np = np.load(VOCAB_PATH)
    vocab = mx.array(vocab_np)
    to_sub = np.full(200000, -1, np.int32)
    to_sub[vocab_np] = np.arange(len(vocab_np))
    train_r, val_r = split_records(load_records(DATA_PATH))
    t0 = time.time()
    train = teacher_cache(train_r, vocab, ROOT / "checkpoints" / "teacher_top64_train.safetensors")
    val = teacher_cache(val_r, vocab, ROOT / "checkpoints" / "teacher_top64_val.safetensors")
    print(f"teacher cached: {len(train)} train, {len(val)} val sequences ({time.time()-t0:.0f}s), "
          f"peak {mx.get_peak_memory()/1e9:.1f} GB, active {mx.get_active_memory()/1e9:.1f} GB", flush=True)

    for depth in args.depths:
        mx.random.seed(0)
        rng = np.random.default_rng(0)
        model = build_drafter(depth, lora=True)
        head = PrunedLMHead(model, vocab)
        log = {"depth": depth, "kept": kept_layers(depth), "args": vars(args), "epochs": []}
        before = evaluate(model, head, val, vocab_np)
        log["epochs"].append({"epoch": 0, **before})
        print(f"\n{depth}L before healing: {before}", flush=True)
        steps = args.epochs * (len(train) // args.batch_size)
        sched = optim.join_schedules([optim.linear_schedule(0, args.lr, 30), optim.cosine_decay(args.lr, steps - 30, 1e-5)], [30])
        opt = optim.AdamW(sched, weight_decay=0.01)

        grad_fn = nn.value_and_grad(model, distill_loss(head))
        best, step = 0.0, 0
        for epoch in range(1, args.epochs + 1):
            t1, losses = time.time(), []
            order = rng.permutation(len(train))
            for s in range(0, len(order) - args.batch_size + 1, args.batch_size):
                loss, grads = grad_fn(model, *collate([train[i] for i in order[s:s + args.batch_size]], to_sub))
                grads, _ = optim.clip_grad_norm(grads, 1.0)
                opt.update(model, grads)
                mx.eval(loss, model.trainable_parameters(), opt.state)
                losses.append(loss.item())
                step += 1
                if step in (1, 10, 25, 50) or step % 100 == 0:
                    print(f"    step {step}: loss {np.mean(losses[-10:]):.3f}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
            m = evaluate(model, head, val, vocab_np)
            log["epochs"].append({"epoch": epoch, "loss": float(np.mean(losses)), "sec": time.time() - t1, **m})
            print(f"{depth}L epoch {epoch}: loss {np.mean(losses):.3f}  top1 {m['top1']*100:.1f}%  "
                  f"tau4 {m['tau4']:.2f}  tau7 {m['tau7']:.2f}  ({time.time()-t1:.0f}s, "
                  f"peak {mx.get_peak_memory()/1e9:.1f} GB)", flush=True)
            if m["tau7"] > best:
                best = m["tau7"]
                mx.save_safetensors(str(adapter_path(depth)), dict(nn.utils.tree_flatten(model.trainable_parameters())))
            if args.max_steps and step >= args.max_steps:
                break
        model.load_weights(str(adapter_path(depth)), strict=False)
        fused = evaluate(fuse(model), head, val, vocab_np)
        log["fused_4bit"] = fused
        print(f"{depth}L best epoch, as plain 4-bit layers: {fused}", flush=True)
        (ROOT / "results" / f"heal_{depth}L.json").write_text(json.dumps(log, indent=1))
        del model, head, opt, grad_fn
        clear_mlx_cache()


if __name__ == "__main__":
    main()
