"""Build training data for AgentJEPA from agent trajectories (+ optional reasoning traces).

Every assistant turn of a trajectory becomes one sample:

  STATE  = <|task|> task text <|hist|> previous tool calls <|obs|> latest observation <|pa|>
  ACTION = <|act|> thought + tool call <|eoa|> <|po|>
  NEXT   = <|obs|> next observation <|emb|>          (separate sequence, JEPA target only)

  * next-token loss on ACTION tokens (imitation of the expert policy: Claude 3.7 Sonnet)
  * intent-JEPA  : hidden(<|pa|>) -> predictor -> embedding of the action (LLM-JEPA style)
  * world-JEPA   : hidden(<|po|>) -> predictor -> embedding of the next observation
                   (LeWorldModel style action-conditioned latent dynamics)
  * SIGReg on all target embeddings (LeJEPA anti-collapse)

Reasoning traces (question -> thinking + answer) are added as samples with no NEXT.

Output: data/processed/{train,val}.npz with flat uint16 token arrays + offsets.
"""
import argparse
import glob
import json
import os
import random
import re
from array import array

import duckdb
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<|pad|>", "<|task|>", "<|hist|>", "<|obs|>", "<|pa|>", "<|act|>", "<|eoa|>",
            "<|po|>", "<|emb|>", "<|trunc|>", "<|bos|>"]
FUNC_RE = re.compile(r"<function=.*?</function>|<tool_call>.*?</tool_call>", re.S)
ROLE = {"human": "user", "gpt": "assistant", "tool": "tool", "system": "system", "user": "user", "assistant": "assistant"}
PR_RE = re.compile(r"<pr_description>(.*?)</pr_description>", re.S)


def load_trajectories(pattern, resolved_only=True):
    files = sorted(glob.glob(pattern))
    for f in files:
        f = f.replace("\\", "/")
        q = f"select instance_id, resolved, messages from '{f}'"
        if resolved_only:
            q += " where resolved"
        for iid, res, msgs in duckdb.sql(q).fetchall():
            msgs = json.loads(msgs) if isinstance(msgs, str) else msgs
            yield iid, msgs


def norm(m):
    return {"role": ROLE.get(m.get("role") or m.get("from"), m.get("role") or m.get("from")),
            "content": m.get("content") if m.get("content") is not None else m.get("value"),
            "tool_calls": m.get("tool_calls")}


def load_sharegpt_trajs(paths, max_trajs, seed=0):
    """Hermes-style agent traces: conversations=[{from,value}], <think> + <tool_call> in gpt turns."""
    out = []
    for p in paths:
        p = p.replace("\\", "/")
        rows = duckdb.sql(f"""select id, list_filter(conversations, lambda x: x."from" != 'system')
                              from '{p}' order by hash(id) limit {int(max_trajs)}""").fetchall()
        for rid, conv in rows:
            conv = json.loads(conv) if isinstance(conv, str) else conv
            out.append((str(rid), [norm(m) for m in conv]))
    return out


def render_tool_calls(tcs):
    """OpenAI tool_calls -> the SWE-agent text format used elsewhere in the corpus."""
    if not tcs:
        return ""
    out = []
    for tc in tcs:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"input": args}
        params = "".join(f"\n<parameter={k}>{v}</parameter>" for k, v in (args or {}).items())
        out.append(f"\n\n<function={fn.get('name')}>{params}\n</function>")
    return "".join(out)


def content_of(m):
    c = m.get("content")
    if isinstance(c, list):  # list of {type,text}
        c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


def clip_chars(s, head, tail=0):
    if s is None or len(s) <= head + tail:
        return s
    return s[:head] + "\n...\n" + (s[-tail:] if tail else "")


def parse_traj(msgs):
    """-> task, list of (action_text, next_obs_text or None). Char-level pre-clipping keeps RAM low;
    exact token-level truncation happens later in Builder."""
    st = parse_traj_full(msgs)
    if not st:
        return None
    task, steps = st
    return clip_chars(task, 2500, 800), [(act if len(act) < 6000 else act[-6000:],
                                          clip_chars(nxt, 3000, 1500)) for act, nxt in steps]


def parse_traj_full(msgs):
    msgs = [m for m in msgs if m.get("role") != "system"]
    if not msgs or msgs[0].get("role") != "user":
        return None
    first = content_of(msgs[0])
    mt = PR_RE.search(first)
    task = (mt.group(1) if mt else first).strip()
    steps = []
    i = 1
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant":
            act = (content_of(m).strip() + render_tool_calls(m.get("tool_calls"))).strip()
            nxt = None
            if i + 1 < len(msgs) and msgs[i + 1].get("role") in ("user", "tool"):
                nxt = content_of(msgs[i + 1]).strip()
                if nxt.startswith("OBSERVATION:"):
                    nxt = nxt[len("OBSERVATION:"):].strip()
            steps.append((act, nxt))
        i += 1
    return task, steps


def load_reasoning(paths):
    """Generic loader for chat-format reasoning datasets (jsonl / parquet)."""
    out = []
    for p in paths:
        p = p.replace("\\", "/")
        if p.endswith(".jsonl") or p.endswith(".json"):
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
        else:
            cols = [c[0] for c in duckdb.sql(f"describe select * from '{p}'").fetchall()]
            rows = [dict(zip(cols, r)) for r in duckdb.sql(f"select * from '{p}'").fetchall()]
        for r in rows:
            q, a = extract_qa(r)
            if q and a:
                out.append((q, a))
    return out


def extract_qa(r):
    msgs = r.get("messages") or r.get("conversations")
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            msgs = None
    if msgs:
        q = a = think = None
        for m in msgs:
            role = m.get("role") or m.get("from")
            text = m.get("content") or m.get("value") or ""
            if role in ("user", "human") and q is None:
                q = text
            elif role in ("assistant", "gpt") and q is not None and a is None:
                a = text
                think = m.get("thinking") or m.get("reasoning_content") or m.get("reasoning")
        if think and a:
            a = f"<think>\n{think}\n</think>\n{a}"
        return q, a
    q = r.get("problem") or r.get("question") or r.get("prompt") or r.get("input")
    think = r.get("thinking") or r.get("reasoning") or r.get("cot") or r.get("reasoning_content")
    a = r.get("solution") or r.get("answer") or r.get("response") or r.get("output")
    if think and a and "<think>" not in str(a):
        a = f"<think>\n{think}\n</think>\n{a}"
    return q, a


def train_tokenizer(texts, vocab_size, path):
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    tok.save(path)
    return tok


class Builder:
    def __init__(self, tok, a):
        self.tok, self.a = tok, a
        self.sp = {s: tok.token_to_id(s) for s in SPECIALS}
        self.main, self.mo = array("H"), array("q", [0])
        self.nxt, self.no = array("H"), array("q", [0])
        self.meta = array("i")  # flat: act_start, act_end, pa_pos, po_pos, kind
        self.cache = {}

    def enc(self, s):
        return self.tok.encode(s).ids if s else []

    def head_tail(self, ids, n, tail_frac=0.35):
        if len(ids) <= n:
            return ids
        t = int(n * tail_frac)
        h = n - t - 1
        return ids[:h] + [self.sp["<|trunc|>"]] + (ids[-t:] if t else [])

    def add(self, state_ids, act_ids, next_ids, kind):
        sp = self.sp
        seq = state_ids + [sp["<|pa|>"], sp["<|act|>"]]
        a0 = len(seq)
        seq += act_ids + [sp["<|eoa|>"]]
        a1 = len(seq)
        seq += [sp["<|po|>"]]
        self.main.extend(seq); self.mo.append(len(self.main))
        if next_ids:
            n = [sp["<|obs|>"]] + next_ids + [sp["<|emb|>"]]
            self.nxt.extend(n)
        self.no.append(len(self.nxt))
        self.meta.extend((a0, a1, a0 - 2, a1, kind))

    def add_traj(self, task, steps, kind=0):
        a, sp = self.a, self.sp
        task_ids = self.head_tail(self.enc(task), a.task_tokens)
        calls_hist = []
        prev_obs = []
        for act, nxt in steps:
            act_ids = self.enc(act)
            if len(act_ids) > a.act_tokens:  # keep the tool call, trim the thought from the front
                act_ids = [sp["<|trunc|>"]] + act_ids[-(a.act_tokens - 1):]
            hist = []
            for c in reversed(calls_hist):
                if len(hist) + len(c) > a.hist_tokens:
                    break
                hist = c + hist
            state = [sp["<|task|>"]] + task_ids + [sp["<|hist|>"]] + hist + [sp["<|obs|>"]] + prev_obs
            next_ids = self.head_tail(self.enc(nxt), a.next_tokens, 0.25) if nxt else []
            self.add(state, act_ids, next_ids, kind)
            m = FUNC_RE.findall(act)
            if m:
                calls_hist.append(self.head_tail(self.enc("\n".join(m)), 64))
            prev_obs = self.head_tail(self.enc(nxt), a.obs_tokens) if nxt else []

    def add_reasoning(self, q, ans):
        a, sp = self.a, self.sp
        q_ids = self.head_tail(self.enc(q), a.task_tokens + a.obs_tokens)
        ans_ids = self.enc(ans)
        budget = a.max_len - len(q_ids) - 8
        if len(ans_ids) > budget:  # keep start of thinking and the final answer
            ans_ids = self.head_tail(ans_ids, budget, 0.3)
        self.add([sp["<|task|>"]] + q_ids + [sp["<|hist|>"], sp["<|obs|>"]], ans_ids, [], 1)

    def save(self, path):
        np.savez(path, main=np.frombuffer(self.main, np.uint16), main_off=np.frombuffer(self.mo, np.int64),
                 nxt=np.frombuffer(self.nxt, np.uint16), nxt_off=np.frombuffer(self.no, np.int64),
                 meta=np.frombuffer(self.meta, np.int32).reshape(-1, 5))
        print(f"saved {path}: {len(self.meta)//5} samples, {len(self.main)/1e6:.1f}M main tokens, "
              f"{len(self.nxt)/1e6:.1f}M next-obs tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="data/raw/swe_smith/data/tool-*.parquet")
    ap.add_argument("--reasoning", nargs="*", default=[])
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--max-train-trajs", type=int, default=0)
    ap.add_argument("--task-tokens", type=int, default=192)
    ap.add_argument("--hist-tokens", type=int, default=160)
    ap.add_argument("--obs-tokens", type=int, default=288)
    ap.add_argument("--act-tokens", type=int, default=320)
    ap.add_argument("--next-tokens", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--reasoning-repeat", type=int, default=1)
    ap.add_argument("--sharegpt", nargs="*", default=[], help="hermes-style agent trace parquet files")
    ap.add_argument("--max-sharegpt-trajs", type=int, default=2000, help="per file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0)

    trajs = []
    for iid, msgs in load_trajectories(a.traj):
        p = parse_traj(msgs)
        if p and p[1]:
            trajs.append((iid, *p))
    print("trajectories (resolved):", len(trajs))
    # split by repository so validation tasks come from unseen repos/instances
    repos = sorted({t[0].split(".")[0] for t in trajs})
    random.shuffle(repos)
    n_val = max(1, int(len(repos) * a.val_frac))
    val_repos = set(repos[:n_val])
    train = [t for t in trajs if t[0].split(".")[0] not in val_repos]
    val = [t for t in trajs if t[0].split(".")[0] in val_repos]
    random.shuffle(train)
    if a.max_train_trajs:
        train = train[:a.max_train_trajs]
    print(f"repos={len(repos)} val_repos={n_val} train_trajs={len(train)} val_trajs={len(val)}")

    sg = []
    for _, msgs in load_sharegpt_trajs(a.sharegpt, a.max_sharegpt_trajs):
        p = parse_traj(msgs)
        if p and p[1]:
            sg.append(p)
    random.shuffle(sg)
    n_sv = min(100, len(sg) // 20)
    sg_val, sg_train = sg[:n_sv], sg[n_sv:]
    print("sharegpt agent trajectories:", len(sg))
    reasoning = load_reasoning(a.reasoning) if a.reasoning else []
    random.shuffle(reasoning)
    n_rv = min(100, len(reasoning) // 20)
    r_val, r_train = reasoning[:n_rv], reasoning[n_rv:]
    print("reasoning samples:", len(reasoning))

    tok_path = os.path.join(a.out, "tokenizer.json")
    if not os.path.exists(tok_path):
        def corpus():
            for _, task, steps in train[:3000]:
                yield task
                for act, nxt in steps:
                    yield act
                    if nxt:
                        yield nxt[:4000]
            for q, ans in r_train[:2000]:
                yield q
                yield ans
            for task, steps in sg_train[:1500]:
                yield task
                for act, nxt in steps:
                    yield act
                    if nxt:
                        yield nxt[:3000]
        tok = train_tokenizer(corpus(), a.vocab, tok_path)
    else:
        tok = Tokenizer.from_file(tok_path)

    for name, tr, sgs, rs, rep in (("train", train, sg_train, r_train, a.reasoning_repeat), ("val", val, sg_val, r_val, 1)):
        b = Builder(tok, a)
        for k, (_, task, steps) in enumerate(tr):
            b.add_traj(task, steps)
            if k % 2000 == 0:
                print(name, k, len(b.meta) // 5, flush=True)
        for task, steps in sgs:
            b.add_traj(task, steps, kind=2)
        for _ in range(rep):
            for q, ans in rs:
                b.add_reasoning(q, ans)
        b.save(os.path.join(a.out, f"{name}.npz"))


if __name__ == "__main__":
    main()
