"""Fourier analysis of the trained network, following Nanda et al. (2023),
"Progress measures for grokking via mechanistic interpretability".

The claim being tested: the network computes (a + b) mod p by embedding
each input as cos(w a), sin(w a) for a few frequencies w = 2 pi k / p,
multiplying them in the MLP, and producing logits proportional to
cos(w (a + b - c)), which peak at c = a + b mod p.
"""
import math

import torch
import torch.nn.functional as F

from .model import all_pairs


def basis(p: int) -> torch.Tensor:
    """Orthonormal Fourier basis of R^p, as rows: constant, then cos k, sin k
    for k = 1 .. (p - 1) / 2. Row 2k - 1 is cos k, row 2k is sin k."""
    x = torch.arange(p, dtype=torch.float64)
    rows = [torch.full((p,), 1 / math.sqrt(p), dtype=torch.float64)]
    for k in range(1, (p - 1) // 2 + 1):
        w = 2 * math.pi * k / p
        rows += [torch.cos(w * x) * math.sqrt(2 / p), torch.sin(w * x) * math.sqrt(2 / p)]
    return torch.stack(rows)


def embedding_spectrum(model, p):
    """Share of the token embedding's (non-constant) energy at each
    frequency k = 1 .. (p-1)/2."""
    E = model.embed[0, :p].detach().double()
    C = basis(p) @ E
    energy = C[1:].pow(2).sum(1).view(-1, 2).sum(1)
    return energy / energy.sum()


@torch.no_grad()
def logits_and_neurons(model, p):
    cache = {}
    logits = model(all_pairs(p), cache=cache)[0].double()
    return logits.view(p, p, p), cache["neurons"][0].double().view(p, p, -1)


def _templates(p, k):
    r = torch.arange(p, dtype=torch.float64)
    angle = 2 * math.pi * k / p * (r[:, None, None] + r[None, :, None] - r[None, None, :])
    return torch.cos(angle), torch.sin(angle)


def logit_components(logits, p):
    """For every frequency k, the part of the logits that lies in
    span{cos(w_k (a + b - c)), sin(w_k (a + b - c))}.

    Returns (fve, parts): fve[k-1] is the share of logit variance (after
    removing each input's mean over c, which softmax ignores) explained by
    frequency k, and parts[k] is that component as a (p, p, p) tensor.
    The templates for different k are orthogonal, so the shares add up.
    """
    L = logits - logits.mean(-1, keepdim=True)
    total = L.pow(2).sum()
    fve, parts = [], {}
    for k in range(1, (p - 1) // 2 + 1):
        part = torch.zeros_like(L)
        for T in _templates(p, k):
            part += (L * T).sum() / T.pow(2).sum() * T
        parts[k] = part
        fve.append((part.pow(2).sum() / total).item())
    return torch.tensor(fve, dtype=torch.float64), parts, logits.mean(-1, keepdim=True)


def key_frequencies(fve, threshold=0.01):
    """Frequencies that each explain at least `threshold` of logit variance."""
    return [k + 1 for k in torch.nonzero(fve >= threshold)[:, 0].tolist()]


def restricted_and_excluded(logits, p, keys, parts=None, mean=None):
    """Logits kept to the key-frequency components only (restricted), and with
    those components removed (excluded)."""
    if parts is None:
        _, parts, mean = logit_components(logits, p)
    kept = sum(parts[k] for k in keys)
    centred = logits - mean
    return mean + kept, logits - kept


def loss_and_acc(logits, p, mask):
    """Cross-entropy and accuracy over the pairs selected by mask (p*p,)."""
    flat = logits.reshape(p * p, p)
    labels = all_pairs(p).sum(1) % p
    return (F.cross_entropy(flat[mask], labels[mask]).item(),
            (flat[mask].argmax(-1) == labels[mask]).double().mean().item())


def neuron_frequencies(neurons, p):
    """For each MLP neuron (activation over all (a, b)), the frequency k that
    explains most of its variance, and the share it explains.

    A neuron's activation is expanded in the 2D Fourier basis. Frequency k
    owns the terms that involve only k: cos/sin(w_k a), cos/sin(w_k b) and
    their four products.
    """
    B = basis(p)
    C = torch.einsum("ia,abn,jb->ijn", B, neurons, B)  # (p, p, neurons)
    C[0, 0] = 0  # drop the mean
    total = C.pow(2).sum((0, 1))
    share = []
    for k in range(1, (p - 1) // 2 + 1):
        idx = [2 * k - 1, 2 * k]
        e = C[0, idx].pow(2).sum(0) + C[idx, 0].pow(2).sum(0) + C[idx][:, idx].pow(2).sum((0, 1))
        share.append(e / total)
    share = torch.stack(share)  # (freqs, neurons)
    best = share.max(0)
    alive = total > 1e-8 * total.max()
    return best.indices + 1, best.values, alive


@torch.no_grad()
def ablate_embedding(model, p, keep=None, remove=None):
    """Accuracy on all pairs after projecting the input embedding onto (keep)
    or away from (remove) a set of frequencies. The constant direction and
    the '=' token are never touched."""
    B = basis(p).to(model.embed.dtype)
    rows = []
    for k in range(1, (p - 1) // 2 + 1):
        if (keep is not None and k not in keep) or (remove is not None and k in remove):
            rows += [2 * k - 1, 2 * k]
    E = model.embed[0, :p]
    drop = B[rows]
    original = model.embed.clone()
    model.embed[0, :p] = E - drop.T @ (drop @ E)
    logits = model(all_pairs(p))[0]
    model.embed.copy_(original)
    labels = all_pairs(p).sum(1) % p
    return (logits.argmax(-1) == labels).float().mean().item()
