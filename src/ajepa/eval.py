"""Held-out evaluation of AgentJEPA checkpoints.

For validation samples (from repositories never seen in training) we feed the state up to
<|act|> and greedily decode the action until <|eoa|>, then compare the predicted tool call
with the expert's (Claude 3.7 Sonnet for SWE, Kimi/GLM for general agent traces):

  well_formed : output contains a parsable tool call
  tool        : same tool name (bash / str_replace_editor / submit / JSON tool name)
  subcmd      : str_replace_editor sub-command (view/create/str_replace/...) or bash program
  target      : same file path (editor) or same full first command line (bash)
  exact       : identical tool call (normalised whitespace)

Also reports teacher-forced action-token cross-entropy per data kind.
"""
import argparse
import json
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .model import AgentJEPA, Config, apply_rope

FN = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)
TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_call(text):
    m = FN.findall(text)
    if m:
        name, body = m[-1]
        params = {k: v.strip() for k, v in PARAM.findall(body)}
        return {"tool": name, **params}
    m = TC.findall(text)
    if m:
        try:
            j = json.loads(m[0])
            return {"tool": j.get("name"), **{k: json.dumps(v) if not isinstance(v, str) else v
                                              for k, v in (j.get("arguments") or {}).items()}}
        except Exception:
            return None
    return None


def subcmd(c):
    if c is None:
        return None
    if c["tool"] == "str_replace_editor":
        return c.get("command")
    if c["tool"] == "bash":
        cmd = c.get("command", "").strip()
        cmd = re.sub(r"^cd\s+\S+\s*&&\s*", "", cmd)
        return cmd.split()[0] if cmd else ""
    return c["tool"]


def target(c):
    if c is None:
        return None
    if c["tool"] == "str_replace_editor":
        return (c.get("command"), c.get("path"))
    if c["tool"] == "bash":
        return " ".join(c.get("command", "").split())
    return json.dumps(c, sort_keys=True)


# ---------------- KV-cached greedy decoding ----------------
def block_step(b, x, cos, sin, cache, pos):
    B, T, D = x.shape
    q, k, v = b.qkv(b.n1(x)).view(B, T, 3, b.h, D // b.h).permute(2, 0, 3, 1, 4)
    c, s = cos[pos:pos + T], sin[pos:pos + T]
    q, k = apply_rope_at(q, c, s), apply_rope_at(k, c, s)
    if cache.get("k") is not None:
        k = torch.cat([cache["k"], k], 2)
        v = torch.cat([cache["v"], v], 2)
    cache["k"], cache["v"] = k, v
    y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
    x = x + b.o(y.transpose(1, 2).reshape(B, T, D))
    a_, b_ = b.w12(b.n2(x)).chunk(2, -1)
    return x + b.w3(F.silu(a_) * b_)


def apply_rope_at(x, c, s):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


def forward_cached(m, idx, caches, pos):
    x = m.emb(idx)
    li = 0
    for b in m.prelude:
        x = block_step(b, x, m.cos, m.sin, caches[li], pos); li += 1
    for r in range(m.c.loops):
        x = x + m.loop_emb[min(r, m.loop_emb.size(0) - 1)]
        for b in m.core:
            x = block_step(b, x, m.cos, m.sin, caches[li], pos); li += 1
    for b in m.coda:
        x = block_step(b, x, m.cos, m.sin, caches[li], pos); li += 1
    return m.logits(m.norm(x[:, -1]))


@torch.no_grad()
def greedy(m, prompt, max_new, stop_id):
    n_layers = len(m.prelude) + len(m.core) * m.c.loops + len(m.coda)
    caches = [dict() for _ in range(n_layers)]
    idx = torch.tensor([prompt])
    lg = forward_cached(m, idx, caches, 0)
    pos, out = len(prompt), []
    for _ in range(max_new):
        t = int(lg.argmax(-1))
        if t == stop_id or pos >= m.c.max_len + 7:
            break
        out.append(t)
        lg = forward_cached(m, torch.tensor([[t]]), caches, pos)
        pos += 1
    return out


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = AgentJEPA(Config(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--n", type=int, default=300, help="samples per kind for decoding")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(f"{a.data}/tokenizer.json")
    eoa = tok.token_to_id("<|eoa|>")
    z = np.load(f"{a.data}/val.npz")
    main_, mo, meta = z["main"], z["main_off"], z["meta"]
    rng = np.random.default_rng(0)
    picks = {k: rng.permutation(np.where(meta[:, 4] == k)[0])[:a.n] for k in (0, 2)}
    tf_picks = {k: rng.permutation(np.where(meta[:, 4] == k)[0])[:600] for k in (0, 1, 2)}
    results = {}
    for path in a.ckpt:
        m, ck = load(path)
        t0 = time.time()
        res = {"ckpt": path, "step": ck["step"], "params_M": round(m.n_params() / 1e6, 2)}
        # teacher-forced CE per kind
        names = {0: "swe", 1: "reasoning", 2: "agent"}
        with torch.no_grad():
            for k, ids in tf_picks.items():
                tot, n = 0.0, 0
                for i in ids:
                    s = main_[mo[i]:mo[i + 1]].astype(np.int64)[-m.c.max_len:]
                    a0, a1 = int(meta[i, 0]), int(meta[i, 1])
                    off = (mo[i + 1] - mo[i]) - len(s)
                    a0, a1 = a0 - off, a1 - off
                    h = m.hidden(torch.from_numpy(s)[None])[0]
                    lg = m.logits(h[a0 - 1:a1 - 1])
                    tot += F.cross_entropy(lg, torch.from_numpy(s[a0:a1]), reduction="sum").item()
                    n += a1 - a0
                res[f"ce_{names[k]}"] = round(tot / n, 4)
        # greedy decoding of the next tool call
        for k, ids in picks.items():
            c = dict(well_formed=0, tool=0, subcmd=0, target=0, exact=0, n=0)
            examples = []
            for i in ids:
                s = main_[mo[i]:mo[i + 1]].tolist()
                a0, a1 = int(meta[i, 0]), int(meta[i, 1])
                prompt = s[:a0][-(m.c.max_len - 64):]
                gold = parse_call(tok.decode(s[a0:a1 - 1]))
                if gold is None:
                    continue
                pred_txt = tok.decode(greedy(m, prompt, a.max_new, eoa))
                pred = parse_call(pred_txt)
                c["n"] += 1
                c["well_formed"] += pred is not None
                if pred is not None:
                    c["tool"] += pred["tool"] == gold["tool"]
                    c["subcmd"] += subcmd(pred) == subcmd(gold)
                    c["target"] += target(pred) == target(gold)
                    c["exact"] += pred == gold
                if len(examples) < 5:
                    examples.append({"gold": gold, "pred": pred, "pred_text": pred_txt[-400:]})
            name = names[k]
            for key in ("well_formed", "tool", "subcmd", "target", "exact"):
                res[f"{name}_{key}"] = round(c[key] / max(1, c["n"]), 4)
            res[f"{name}_n"] = c["n"]
            res[f"{name}_examples"] = examples
        res["eval_seconds"] = round(time.time() - t0)
        results[path] = res
        print(json.dumps({k: v for k, v in res.items() if not k.endswith("examples")}), flush=True)
    if a.out:
        json.dump(results, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
