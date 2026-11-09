"""AgentJEPA: a tiny decoder-only transformer trained with
   next-token loss + intent-JEPA + world-model-JEPA + SIGReg.

Backbone: RMSNorm, RoPE, SwiGLU, tied embeddings, SDPA causal attention.
Optional recurrent depth (TRM / looped-transformer idea): the middle "core"
block stack is applied `loops` times with shared weights, giving more effective
depth ("thinking compute") without more parameters.

JEPA parts (only used in training / optional reranking, free at inference):
  enc_proj : hidden(<|emb|>) of a target segment -> latent z (BN-MLP, as in LeWorldModel)
  pred_act : hidden(<|pa|>)  -> predicted latent of the upcoming action  (LLM-JEPA)
  pred_obs : hidden(<|po|>)  -> predicted latent of the next observation (LeWM world model)
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 8192
    d: int = 384
    n_head: int = 6
    n_prelude: int = 2
    n_core: int = 4
    n_coda: int = 2
    loops: int = 1
    ffn_mult: float = 8 / 3
    max_len: int = 1024
    latent: int = 256
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_cache(T, hd, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(torch.arange(T).float(), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):  # x: B,H,T,hd
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.size(2)], sin[: x.size(2)]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h = c.n_head
        self.n1, self.n2 = RMSNorm(c.d), RMSNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        hid = int(c.ffn_mult * c.d / 64 + 0.5) * 64
        self.w12 = nn.Linear(c.d, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, c.d, bias=False)
        self.drop = c.dropout

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + F.dropout(self.o(y.transpose(1, 2).reshape(B, T, D)), self.drop, self.training)
        a, b = self.w12(self.n2(x)).chunk(2, -1)
        return x + F.dropout(self.w3(F.silu(a) * b), self.drop, self.training)


def mlp(d_in, d_out, bn=True):
    return nn.Sequential(nn.Linear(d_in, 2 * d_in), nn.BatchNorm1d(2 * d_in) if bn else nn.Identity(),
                         nn.GELU(), nn.Linear(2 * d_in, d_out))


class AgentJEPA(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.prelude = nn.ModuleList([Block(c) for _ in range(c.n_prelude)])
        self.core = nn.ModuleList([Block(c) for _ in range(c.n_core)])
        self.coda = nn.ModuleList([Block(c) for _ in range(c.n_coda)])
        # loop-step embedding so the shared core knows which iteration it is in
        self.loop_emb = nn.Parameter(torch.zeros(max(1, c.loops), c.d))
        self.norm = RMSNorm(c.d)
        self.enc_proj = mlp(c.d, c.latent)
        self.pred_act = mlp(c.d, c.latent)
        self.pred_obs = mlp(c.d, c.latent)
        cos, sin = rope_cache(c.max_len + 8, c.d // c.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("o.weight") or n.endswith("w3.weight"):
                nn.init.normal_(p, 0, 0.02 / math.sqrt(2 * (c.n_prelude + c.n_core * c.loops + c.n_coda)))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def hidden(self, idx, loops=None):
        loops = loops or self.c.loops
        x = self.emb(idx)
        for b in self.prelude:
            x = b(x, self.cos, self.sin)
        for r in range(loops):
            x = x + self.loop_emb[min(r, self.loop_emb.size(0) - 1)]
            for b in self.core:
                x = b(x, self.cos, self.sin)
        for b in self.coda:
            x = b(x, self.cos, self.sin)
        return self.norm(x)

    def logits(self, h):
        return h @ self.emb.weight.t()

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new=256, stop_id=None, temperature=0.0, top_k=0):
        for _ in range(max_new):
            ctx = idx[:, -self.c.max_len:]
            lg = self.logits(self.hidden(ctx)[:, -1])
            if temperature <= 0:
                nxt = lg.argmax(-1, keepdim=True)
            else:
                lg = lg / temperature
                if top_k:
                    v, _ = lg.topk(top_k)
                    lg[lg < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(lg, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stop_id is not None and (nxt == stop_id).all():
                break
        return idx
