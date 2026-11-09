"""Train AgentJEPA (or the NTP-only baseline with --jepa 0) on CPU.

Loss = L_NTP(action tokens)
     + alpha * [ MSE(pred_act(h_pa), z_act) + MSE(pred_obs(h_po), z_next) ]
     + lam   * SIGReg([z_act; z_next])

The LR schedule is driven by wall-clock (fraction of --hours elapsed) so a run
always completes a full warmup + cosine decay inside its time budget.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from .model import AgentJEPA, Config
from .sigreg import SIGReg

PAD, EMB = 0, 8  # ids of <|pad|>, <|emb|> (SPECIALS order in prep_data)


class Data:
    def __init__(self, path, max_len):
        z = np.load(path)
        self.main, self.mo = z["main"], z["main_off"]
        self.nxt, self.no = z["nxt"], z["nxt_off"]
        self.meta = z["meta"]
        self.max_len = max_len
        self.tgt_max = 256
        self.lens = np.diff(self.mo)
        self.n = len(self.meta)

    def batches(self, tok_budget, rng, shuffle=True, max_seqs=24):
        """Length-bucketed batches with ~tok_budget padded tokens each."""
        idx = rng.permutation(self.n) if shuffle else np.arange(self.n)
        chunk = 2048
        out = []
        for s in range(0, len(idx), chunk):
            c = idx[s:s + chunk]
            c = c[np.argsort(self.lens[c])]
            b = []
            mx = 0
            for i in c:
                L = min(self.lens[i], self.max_len)
                if b and (max(mx, L) * (len(b) + 1) > tok_budget or len(b) >= max_seqs):
                    out.append(b); b, mx = [], 0
                b.append(i); mx = max(mx, L)
            if b:
                out.append(b)
        if shuffle:
            rng.shuffle(out)
        return out

    def collate(self, ids, jepa_max=16, rng=None):
        B = len(ids)
        rows = [self.main[self.mo[i]:self.mo[i + 1]].astype(np.int64) for i in ids]
        meta = self.meta[ids].copy()
        # left-truncate overlong rows (keep the action at the end)
        for k, r in enumerate(rows):
            if len(r) > self.max_len:
                cut = len(r) - self.max_len
                rows[k] = r[cut:]
                meta[k, :4] -= cut
        T = max(len(r) for r in rows)
        x = np.full((B, T), PAD, np.int64)
        for k, r in enumerate(rows):
            x[k, :len(r)] = r
        # JEPA targets on a random subset of <= jepa_max samples (bounds memory; LLM-JEPA "loss dropout")
        rng = rng or np.random.default_rng(0)
        sub = np.sort(rng.permutation(B)[:jepa_max])
        # action target sequences: <|act|> action <|emb|>
        # (long reasoning answers: keep <|act|> + the last tgt_max-2 tokens, where the answer / tool call is)
        acts = []
        for k in sub:
            seg = rows[k][meta[k, 0] - 1:meta[k, 1] - 1]
            if len(seg) > self.tgt_max - 1:
                seg = np.concatenate([seg[:1], seg[-(self.tgt_max - 2):]])
            acts.append(np.concatenate([seg, [EMB]]))
        nxts = [self.nxt[self.no[ids[k]]:self.no[ids[k] + 1]].astype(np.int64) for k in sub]
        has_next = np.array([len(n) > 0 for n in nxts])
        tg = acts + [n for n in nxts if len(n)]
        Tt = max(len(t) for t in tg)
        y = np.full((len(tg), Tt), PAD, np.int64)
        for k, t in enumerate(tg):
            y[k, :len(t)] = t
        tlen = np.array([len(t) for t in tg])
        return (torch.from_numpy(x), torch.from_numpy(meta), torch.from_numpy(y),
                torch.from_numpy(tlen), torch.from_numpy(has_next), torch.from_numpy(sub))


def compute_loss(model, sig, batch, args, use_jepa):
    x, meta, y, tlen, has_next, sub = batch
    B = x.size(0)
    h = model.hidden(x)
    # next-token loss on action tokens (+<|eoa|>) only
    pos, tgt = [], []
    for b in range(B):
        a0, a1 = int(meta[b, 0]), int(meta[b, 1])
        p = torch.arange(a0 - 1, a1 - 1)
        pos.append(b * x.size(1) + p)
        tgt.append(x[b, a0:a1])
    pos, tgt = torch.cat(pos), torch.cat(tgt)
    hs = h.reshape(-1, h.size(-1))[pos]
    lm = F.cross_entropy(model.logits(hs), tgt)
    out = {"lm": lm.item(), "ntok": int(tgt.numel())}
    loss = lm
    if use_jepa:
        ht = model.hidden(y)
        z = model.enc_proj(ht[torch.arange(y.size(0)), tlen - 1])
        S = sub.numel()
        z_act, z_next = z[:S], z[S:]
        bi, ms = sub, meta[sub]
        p_act = model.pred_act(h[bi, ms[:, 2]])
        l_int = F.mse_loss(p_act, z_act)
        if has_next.any():
            p_obs = model.pred_obs(h[bi[has_next], ms[has_next, 3]])
            l_wm = F.mse_loss(p_obs, z_next)
        else:
            l_wm = torch.zeros(())
        l_sig = sig(z)
        loss = loss + args.alpha * (l_int + l_wm) + args.lam * l_sig
        out.update(intent=l_int.item(), world=l_wm.item(), sigreg=l_sig.item())
    out["loss"] = loss.item()
    return loss, out


@torch.no_grad()
def evaluate(model, sig, data, args, use_jepa, max_batches=60):
    model.eval()
    rng = np.random.default_rng(123)
    bs = data.batches(args.tok_budget, rng)[:max_batches]
    agg, ntok = {}, 0
    for ids in bs:
        _, o = compute_loss(model, sig, data.collate(ids, args.jepa_max), args, True)
        w = o["ntok"]
        ntok += w
        for k, v in o.items():
            if k != "ntok":
                agg[k] = agg.get(k, 0.0) + v * w
    model.train()
    return {k: v / ntok for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/ajepa")
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--jepa", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--slices", type=int, default=512)
    ap.add_argument("--jepa-max", type=int, default=16, help="max samples per batch that get JEPA targets")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.02, help="fraction of time budget")
    ap.add_argument("--tok-budget", type=int, default=12288)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-prelude", type=int, default=2)
    ap.add_argument("--n-core", type=int, default=4)
    ap.add_argument("--n-coda", type=int, default=2)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tr = Data(os.path.join(args.data, "train.npz"), args.max_len)
    va = Data(os.path.join(args.data, "val.npz"), args.max_len)
    cfg = Config(d=args.d, n_head=args.n_head, n_prelude=args.n_prelude, n_core=args.n_core,
                 n_coda=args.n_coda, loops=args.loops, max_len=args.max_len)
    model = AgentJEPA(cfg)
    sig = SIGReg(args.slices)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": other, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    step, elapsed0 = 0, 0.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, elapsed0 = ck["step"], ck["elapsed"]
    json.dump({**vars(args), "params": model.n_params(), "cfg": cfg.__dict__},
              open(os.path.join(args.out, "config.json"), "w"), indent=2)
    print(f"params={model.n_params()/1e6:.2f}M train={tr.n} val={va.n} jepa={args.jepa}", flush=True)
    logf = open(os.path.join(args.out, "log.jsonl"), "a")
    budget = args.hours * 3600
    t0 = time.time() - elapsed0
    best = float("inf")
    tok_seen, t_last = 0, time.time()
    proc = psutil.Process()

    def save(name, el):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "elapsed": el,
                    "cfg": cfg.__dict__, "args": vars(args)}, os.path.join(args.out, name))

    done = False
    while not done:
        for ids in tr.batches(args.tok_budget, rng):
            el = time.time() - t0
            frac = el / budget
            if frac >= 1.0 or (args.max_steps and step >= args.max_steps):
                done = True
                break
            if frac < args.warmup:
                lr = args.lr * frac / args.warmup
            else:
                q = (frac - args.warmup) / (1 - args.warmup)
                lr = args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * q)))
            for g in opt.param_groups:
                g["lr"] = lr
            batch = tr.collate(ids, args.jepa_max, rng)
            loss, o = compute_loss(model, sig, batch, args, bool(args.jepa))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step()
            step += 1
            tok_seen += int(batch[0].numel())
            if step % args.log_every == 0:
                now = time.time()
                rec = {"step": step, "t": round(el), "lr": lr, "gn": round(gn, 3),
                       "tok_s": round(tok_seen / (now - t_last)), "rss_gb": round(proc.memory_info().rss / 2**30, 2),
                       **{k: round(v, 4) for k, v in o.items()}}
                tok_seen, t_last = 0, now
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
            if step % args.eval_every == 0:
                ev = evaluate(model, sig, va, args, bool(args.jepa), max_batches=args.eval_batches)
                rec = {"step": step, "t": round(el), "eval": {k: round(v, 4) for k, v in ev.items()}}
                print(json.dumps(rec), flush=True)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                save("last.pt", el)
                if ev["lm"] < best:
                    best = ev["lm"]
                    save("best.pt", el)
    el = time.time() - t0
    ev = evaluate(model, sig, va, args, bool(args.jepa), max_batches=3 * args.eval_batches)
    rec = {"step": step, "t": round(el), "final_eval": {k: round(v, 4) for k, v in ev.items()}}
    print(json.dumps(rec), flush=True)
    logf.write(json.dumps(rec) + "\n"); logf.flush()
    save("last.pt", el)
    if ev["lm"] < best:
        save("best.pt", el)


if __name__ == "__main__":
    main()
