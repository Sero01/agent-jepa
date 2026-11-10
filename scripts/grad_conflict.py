"""Gradient-conflict diagnostic: do the LM loss and the JEPA losses pull the shared trunk in
opposite directions?

For each checkpoint and K training batches, computes per-loss gradients on the shared trunk
(embeddings + all transformer blocks; excludes the JEPA heads) and reports
  cos(g_lm, g_term)          (<0 = conflict, ~0 = orthogonal, >0 = helps)
  |weight * g_term| / |g_lm| (how hard the term pulls relative to the LM loss)
for term in {intent, world, sigreg, jepa_total}, using the weights each run was trained with.

Usage: PYTHONPATH=src python scripts/grad_conflict.py --ckpt runs/jepa/best.pt runs/jepa_light/best.pt
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from ajepa.model import AgentJEPA, Config
from ajepa.sigreg import SIGReg
from ajepa.train import Data


def flat_grad(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, params)])


def losses(model, sig, batch):
    x, meta, y, tlen, has_next, sub = batch
    B = x.size(0)
    h = model.hidden(x)
    pos, tgt = [], []
    for b in range(B):
        a0, a1 = int(meta[b, 0]), int(meta[b, 1])
        pos.append(b * x.size(1) + torch.arange(a0 - 1, a1 - 1))
        tgt.append(x[b, a0:a1])
    pos, tgt = torch.cat(pos), torch.cat(tgt)
    lm = F.cross_entropy(model.logits(h.reshape(-1, h.size(-1))[pos]), tgt)
    ht = model.hidden(y)
    z = model.enc_proj(ht[torch.arange(y.size(0)), tlen - 1])
    S = sub.numel()
    z_act, z_next = z[:S], z[S:]
    ms = meta[sub]
    l_int = F.mse_loss(model.pred_act(h[sub, ms[:, 2]]), z_act)
    l_wm = (F.mse_loss(model.pred_obs(h[sub[has_next], ms[has_next, 3]]), z_next)
            if has_next.any() else torch.zeros((), requires_grad=True))
    return lm, l_int, l_wm, sig(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--tok-budget", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = Data(f"{a.data}/train.npz", 1024)
    res = {}
    for path in a.ckpt:
        ck = torch.load(path, map_location="cpu")
        targs = ck.get("args", {})
        alpha, lam, jmax = targs.get("alpha", 1.0), targs.get("lam", 0.1), targs.get("jepa_max", 16)
        model = AgentJEPA(Config(**ck["cfg"]))
        model.load_state_dict(ck["model"])
        model.train()
        sig = SIGReg(targs.get("slices", 512))
        heads = {id(p) for m in (model.enc_proj, model.pred_act, model.pred_obs) for p in m.parameters()}
        trunk = [p for p in model.parameters() if id(p) not in heads and p.requires_grad]
        rng = np.random.default_rng(7)
        bs = data.batches(a.tok_budget, rng, max_seqs=8)[:a.batches]
        acc = {k: [] for k in ("intent", "world", "sigreg", "jepa_total")}
        for ids in bs:
            batch = data.collate(ids, jmax, rng)
            lm, li, lw, ls = losses(model, sig, batch)
            g_lm = flat_grad(lm, trunk)
            gs = {"intent": flat_grad(alpha * li, trunk), "world": flat_grad(alpha * lw, trunk),
                  "sigreg": flat_grad(lam * ls, trunk)}
            gs["jepa_total"] = gs["intent"] + gs["world"] + gs["sigreg"]  # gradients are linear
            for k, g in gs.items():
                acc[k].append((F.cosine_similarity(g_lm, g, 0).item(), (g.norm() / g_lm.norm()).item()))
            del gs, g_lm, lm, li, lw, ls
        out = {"alpha": alpha, "lam": lam, "step": ck["step"]}
        for k, v in acc.items():
            v = np.array(v)
            out[k] = {"cos_mean": round(float(v[:, 0].mean()), 4), "cos_std": round(float(v[:, 0].std()), 4),
                      "norm_ratio": round(float(v[:, 1].mean()), 4)}
        res[path] = out
        print(json.dumps({path: out}), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
