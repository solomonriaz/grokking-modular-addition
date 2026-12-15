"""A batch of independent one-layer transformers for (a + b) mod p.

Every parameter has a leading "model" axis, so M runs with different seeds,
weight decays and training sets train in one forward/backward pass. The
models never share weights; the batching only fills the GPU.

The input is three tokens, [a, b, =], and the answer is read at "=". With
one layer only the attention query at "=" can reach the output, so it is
the only query computed. The architecture follows Nanda et al. (2023):
no LayerNorm, learned positions, 4 heads, a ReLU MLP of width 512.
"""
import torch
from torch import nn

PARAMS = ("embed", "pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "b_in", "W_out", "W_U")


class Transformers(nn.Module):
    def __init__(self, models: int, p: int, d_model=128, heads=4, d_mlp=512, generator=None):
        super().__init__()
        self.p, self.heads, self.d_head = p, heads, d_model // heads
        M, d = models, d_model

        def init(*shape, fan_in):
            return nn.Parameter(torch.randn(M, *shape, generator=generator) * fan_in**-0.5)

        self.embed = init(p + 1, d, fan_in=d)  # row p is the "=" token
        self.pos = init(3, d, fan_in=d)
        self.W_Q = init(d, d, fan_in=d)
        self.W_K = init(d, d, fan_in=d)
        self.W_V = init(d, d, fan_in=d)
        self.W_O = init(d, d, fan_in=d)
        self.W_in = init(d, d_mlp, fan_in=d)
        self.b_in = nn.Parameter(torch.zeros(M, d_mlp))
        self.W_out = init(d_mlp, d, fan_in=d_mlp)
        self.W_U = init(d, p, fan_in=d)

    def forward(self, pairs, cache=None):
        """pairs: (N, 2), shared by all models, or (M, N, 2), one set per model.
        Returns logits (M, N, p). If `cache` is a dict, it is filled with
        intermediate activations for analysis.

        Written with bmm rather than einsum: on Apple's MPS backend the
        batched einsum paths were several times slower.
        """
        M, H, D = self.embed.shape[0], self.heads, self.d_head
        if pairs.dim() == 2:
            pairs = pairs.expand(M, -1, -1)
        N = pairs.shape[1]
        equals = torch.full((M, N, 1), self.p, device=pairs.device)
        tokens = torch.cat([pairs, equals], 2)  # (M, N, 3)
        # A one-hot matmul instead of indexing: the scatter in the backward
        # pass of embed[tokens] is slow on MPS, and the vocabulary is tiny.
        onehot = torch.nn.functional.one_hot(tokens, self.p + 1).to(self.embed.dtype)
        x = torch.bmm(onehot.view(M, N * 3, -1), self.embed).view(M, N, 3, -1)
        x = x + self.pos[:, None]  # (M, N, 3, d)
        flat = x.reshape(M, N * 3, -1)
        k = torch.bmm(flat, self.W_K).view(M, N, 3, H, D)
        v = torch.bmm(flat, self.W_V).view(M, N, 3, H, D)
        q = torch.bmm(x[:, :, 2], self.W_Q).view(M, N, 1, H, D)
        attn = ((q * k).sum(-1) / D**0.5).softmax(2)  # (M, N, 3, H)
        mixed = (attn[..., None] * v).sum(2).reshape(M, N, H * D)
        resid = x[:, :, 2] + torch.bmm(mixed, self.W_O)
        neurons = torch.relu(torch.bmm(resid, self.W_in) + self.b_in[:, None])
        resid = resid + torch.bmm(neurons, self.W_out)
        logits = torch.bmm(resid, self.W_U)
        if cache is not None:
            cache.update(attn=attn, neurons=neurons, resid_final=resid)
        return logits


def all_pairs(p: int, device=None) -> torch.Tensor:
    """Every (a, b); row a * p + b is the pair (a, b)."""
    r = torch.arange(p, device=device)
    return torch.cartesian_prod(r, r)


def train_mask(p: int, fraction: float, seed: int) -> torch.Tensor:
    """Boolean mask over all p*p pairs: a random `fraction` of them for training."""
    order = torch.randperm(p * p, generator=torch.Generator().manual_seed(seed))
    mask = torch.zeros(p * p, dtype=torch.bool)
    mask[order[: int(round(fraction * p * p))]] = True
    return mask


class BatchedAdamW:
    """AdamW where every model has its own weight decay.

    Decay is decoupled (Loshchilov & Hutter, 2019): w -= lr * wd * w,
    applied before the Adam step, as in torch.optim.AdamW.
    """

    def __init__(self, params, weight_decay, lr=1e-3, betas=(0.9, 0.98), eps=1e-8):
        self.params, self.wd, self.lr, self.betas, self.eps = list(params), weight_decay, lr, betas, eps
        self.m = [torch.zeros_like(w) for w in self.params]
        self.v = [torch.zeros_like(w) for w in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1**self.t, 1 - b2**self.t
        for w, m, v in zip(self.params, self.m, self.v):
            wd = self.wd.view(-1, *[1] * (w.dim() - 1))
            w.mul_(1 - self.lr * wd)
            m.mul_(b1).add_(w.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(w.grad, w.grad, value=1 - b2)
            w.addcdiv_(m / c1, (v / c2).sqrt().add_(self.eps), value=-self.lr)
            w.grad = None
