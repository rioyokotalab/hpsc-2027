"""Lecture 13: the data and the model shared by train.py and 70_resume.py.

Data: sequences from a fixed random Markov chain over 64 tokens (always generated with seed 1234, no download);
three of the 20,000 documents are empty (length 0). Model: a 2-layer transformer, width 256, 4 heads, dropout 0.1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

V, T, D, H, L = 64, 128, 256, 4, 2  # vocabulary, sequence length, width, heads, layers


def make_data(n=20000, peak=3.0, length=T + 1):
    """n token sequences of the given length and their lengths (T, or 0 for the three empty documents)."""
    g = torch.Generator().manual_seed(1234)
    P = torch.softmax(peak * torch.randn(V, V, generator=g), dim=1)  # transition probabilities
    x = torch.empty(n, length, dtype=torch.long)
    x[:, 0] = torch.randint(V, (n,), generator=g)
    for t in range(length - 1):
        x[:, t + 1] = torch.multinomial(P[x[:, t]], 1, generator=g)[:, 0]
    lens = torch.full((n,), T)
    lens[torch.randint(n, (3,), generator=g)] = 0
    return x, lens


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.drop = nn.Dropout(0.1)

    def attn(self, x):
        B = x.shape[0]
        q, k, v = self.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.mlp(self.ln2(x)))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, D), nn.Parameter(torch.zeros(T, D))
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.ln, self.head = nn.LayerNorm(D), nn.Linear(D, V)

    def forward(self, x):
        h = self.emb(x) + self.pos
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


def param_bits(model):
    """The exact bits of the sum of all parameters (float64), to compare two runs."""
    s = torch.cat([q.detach().double().flatten() for q in model.parameters()]).sum().item()
    return float(s).hex()
