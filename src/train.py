"""Train a batch of runs together, dropping each one from the batch once it
is done, and log train/test curves for all of them."""
import time

import torch
import torch.nn.functional as F

from .model import BatchedAdamW, Transformers, all_pairs, train_mask


def make_models(p, seeds, **kw):
    """One model per seed, stacked. Model i's initial weights depend only on
    seeds[i], not on which other runs share its batch."""
    parts = [Transformers(1, p, generator=torch.Generator().manual_seed(s), **kw) for s in seeds]
    model = Transformers(len(seeds), p, **kw)
    with torch.no_grad():
        for name, w in model.named_parameters():
            w.copy_(torch.cat([getattr(m, name) for m in parts]))
    return model


def keep(model, opt, idx):
    """Keep only the models at positions idx (and their optimiser state)."""
    with torch.no_grad():
        for name, w in list(model.named_parameters()):
            setattr(model, name, torch.nn.Parameter(w[idx].clone()))
    opt.params = list(model.parameters())
    opt.m = [m[idx].clone() for m in opt.m]
    opt.v = [v[idx].clone() for v in opt.v]
    opt.wd = opt.wd[idx]


def single(model, i):
    """A copy of model i as a batch of one, on the CPU."""
    one = Transformers(1, model.p)
    with torch.no_grad():
        for name, w in one.named_parameters():
            w.copy_(getattr(model, name)[i : i + 1].detach().cpu())
    return one


@torch.no_grad()
def evaluate(model, pairs, labels, masks):
    """Per-model train/test loss and accuracy over all p*p pairs."""
    out = {k: [] for k in ("train_loss", "test_loss", "train_acc", "test_acc")}
    for i in range(0, model.embed.shape[0], 8):  # chunk to bound memory
        sub = slice(i, i + 8)
        logits = _forward_subset(model, sub, pairs)
        nll = F.cross_entropy(logits.transpose(1, 2), labels.expand(len(logits), -1), reduction="none")
        right = (logits.argmax(-1) == labels).float()
        for m, mask in zip(range(len(logits)), masks[sub]):
            for split, sel in (("train", mask), ("test", ~mask)):
                out[f"{split}_loss"].append(nll[m][sel].mean().item())
                out[f"{split}_acc"].append(right[m][sel].mean().item())
    return out


def _forward_subset(model, sub, pairs):
    saved = {n: w for n, w in model.named_parameters()}
    view = Transformers.__new__(Transformers)
    torch.nn.Module.__init__(view)
    view.p, view.heads, view.d_head = model.p, model.heads, model.d_head
    for n, w in saved.items():
        setattr(view, n, torch.nn.Parameter(w[sub], requires_grad=False))
    return view(pairs)


def train_runs(runs, p, steps, device, log_every=100, checkpoint_every=0,
               stop_after_grok=None, lr=1e-3, verbose=True):
    """runs: list of dicts with keys name, seed, fraction, weight_decay and,
    optionally, checkpoint=True to keep a copy every `checkpoint_every` steps.

    All runs in one call must share `fraction` (same number of training
    pairs). A run is removed from the batch `stop_after_grok` steps after
    its test accuracy first reaches 99%, if that is set.
    Returns {name: {"curve": [...], "checkpoints": [(step, model)], ...}}.
    """
    fractions = {r["fraction"] for r in runs}
    assert len(fractions) == 1, "one training-set size per batch"
    pairs = all_pairs(p, device)
    labels = pairs.sum(1) % p
    masks = torch.stack([train_mask(p, r["fraction"], r["seed"]) for r in runs]).to(device)
    train_idx = torch.stack([torch.nonzero(m)[:, 0] for m in masks])
    model = make_models(p, [r["seed"] for r in runs]).to(device)
    opt = BatchedAdamW(model.parameters(), torch.tensor([float(r["weight_decay"]) for r in runs], device=device), lr=lr)

    active = list(range(len(runs)))
    results = {r["name"]: {"curve": [], "checkpoints": [], "grokked_at": None} for r in runs}
    start = time.time()
    for step in range(steps + 1):
        if step % log_every == 0 or step == steps:
            stats = evaluate(model, pairs, labels, masks[active])
            norms = [sum(w[j].pow(2).sum() for w in model.parameters()).sqrt().item() for j in range(len(active))]
            done = []
            for j, i in enumerate(active):
                res = results[runs[i]["name"]]
                row = {"step": step, "weight_norm": round(norms[j], 3)}
                row.update({k: round(v[j], 6) for k, v in stats.items()})
                res["curve"].append(row)
                if res["grokked_at"] is None and row["test_acc"] >= 0.99:
                    res["grokked_at"] = step
                if stop_after_grok is not None and not runs[i].get("checkpoint") and res["grokked_at"] is not None and step - res["grokked_at"] >= stop_after_grok:
                    done.append(j)
            if verbose and step % (log_every * 20) == 0:
                accs = " ".join(f"{runs[i]['name']}:{results[runs[i]['name']]['curve'][-1]['test_acc']:.2f}" for i in active)
                print(f"step {step:6d}  {time.time() - start:6.0f}s  {accs}", flush=True)
            if done:
                left = [j for j in range(len(active)) if j not in done]
                if not left:
                    break
                keep(model, opt, torch.tensor(left, device=device))
                active = [active[j] for j in left]
        if checkpoint_every and step % checkpoint_every == 0:
            for j, i in enumerate(active):
                if runs[i].get("checkpoint"):
                    results[runs[i]["name"]]["checkpoints"].append((step, single(model, j)))
        if step == steps:
            break
        x = pairs[train_idx[torch.tensor(active, device=device)]]  # (M, N, 2)
        y = x.sum(-1) % p
        logits = model(x)
        # Mean loss per model, summed over models: each model's gradient is
        # exactly what it would get if trained alone.
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum") / x.shape[1]
        loss.backward()
        opt.step()
    for i, r in enumerate(runs):
        results[r["name"]]["config"] = r
    return results

