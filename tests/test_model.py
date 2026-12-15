import math

import torch
import torch.nn.functional as F

from src.fourier import _templates, ablate_embedding, basis, key_frequencies, logit_components
from src.model import BatchedAdamW, Transformers, all_pairs
from src.train import make_models

P = 17


def reference_forward(m, i, pairs):
    """Straightforward single-model transformer with embedding lookup and a
    full attention computation, for comparison with the batched version."""
    W = {n: getattr(m, n)[i] for n in ("embed", "pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "b_in", "W_out", "W_U")}
    tokens = torch.cat([pairs, torch.full((len(pairs), 1), P)], 1)
    x = W["embed"][tokens] + W["pos"]
    H, D = m.heads, m.d_head
    q = (x @ W["W_Q"]).view(len(x), 3, H, D)
    k = (x @ W["W_K"]).view(len(x), 3, H, D)
    v = (x @ W["W_V"]).view(len(x), 3, H, D)
    scores = torch.einsum("nqhd,nkhd->nhqk", q, k) / math.sqrt(D)
    causal = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    attn = scores.masked_fill(~causal, -torch.inf).softmax(-1)
    z = torch.einsum("nhqk,nkhd->nqhd", attn, v).reshape(len(x), 3, -1)
    r = x + z @ W["W_O"]
    r = r + torch.relu(r @ W["W_in"] + W["b_in"]) @ W["W_out"]
    return (r @ W["W_U"])[:, -1]


def test_batched_forward_matches_reference():
    m = make_models(P, [0, 1, 2], d_model=32, heads=4, d_mlp=64)
    pairs = all_pairs(P)
    out = m(pairs)
    for i in range(3):
        assert torch.allclose(out[i], reference_forward(m, i, pairs), atol=1e-5)


def test_models_do_not_depend_on_batch_mates():
    a = make_models(P, [5, 6], d_model=32, heads=4, d_mlp=64)
    b = make_models(P, [6], d_model=32, heads=4, d_mlp=64)
    assert torch.equal(a.W_in[1], b.W_in[0])


def test_batched_adamw_matches_torch():
    torch.manual_seed(0)
    m = make_models(P, [0, 1], d_model=32, heads=4, d_mlp=64)
    refs =[make_models(P, [s], d_model=32, heads=4, d_mlp=64) for s in (0, 1)]
    wd = torch.tensor([0.0, 1.0])
    opt = BatchedAdamW(m.parameters(), wd)
    ref_opts = [torch.optim.AdamW(r.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=float(w)) for r, w in zip(refs, wd)]
    pairs = all_pairs(P)
    y = pairs.sum(1) % P
    for _ in range(5):
        loss = F.cross_entropy(m(pairs).flatten(0, 1), y.repeat(2), reduction="sum") / len(pairs)
        loss.backward()
        opt.step()
        for r, o in zip(refs, ref_opts):
            o.zero_grad()
            F.cross_entropy(r(pairs)[0], y).backward()
            o.step()
    for i in range(2):
        assert torch.allclose(m.W_in[i], refs[i].W_in[0], atol=1e-6)


def test_fourier_basis_is_orthonormal():
    B = basis(P)
    assert torch.allclose(B @ B.T, torch.eye(P, dtype=B.dtype), atol=1e-12)


def test_logit_decomposition_recovers_planted_frequencies():
    c3, _ = _templates(P, 3)
    _, s5 = _templates(P, 5)
    L = 2 * c3 + 1 * s5 + torch.randn(P, P, 1, dtype=torch.float64)
    fve, _, _ = logit_components(L, P)
    assert key_frequencies(fve) == [3, 5]
    assert math.isclose(fve[2].item(), 0.8, abs_tol=1e-9)


def test_embedding_ablation_keeping_everything_is_a_no_op():
    m = make_models(P, [0])
    labels = all_pairs(P).sum(1) % P
    before = (m(all_pairs(P))[0].argmax(-1) == labels).float().mean().item()
    after = ablate_embedding(m, P, keep=list(range(1, P // 2 + 1)))
    assert math.isclose(before, after, abs_tol=1e-6)
