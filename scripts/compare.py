"""Compare AgentJEPA vs baseline eval curves (from runs/*/log.jsonl) and the decoding eval.

Usage: python scripts/compare.py [runs/eval_results.json]  -> prints markdown
"""
import json
import sys


def evals(path):
    out = []
    for l in open(path):
        j = json.loads(l)
        if "eval" in j:
            out.append((j["step"], j["t"], j["eval"]["lm"]))
        if "final_eval" in j:
            out.append((j["step"], j["t"], j["final_eval"]["lm"], "final"))
    return out


def at_time(ev, t):
    best = None
    for e in ev:
        if e[1] <= t:
            best = e
    return best


j, b = evals("runs/jepa/log.jsonl"), evals("runs/base/log.jsonl")
print("### Held-out action-token loss (val repos), every eval\n")
print("| step | AgentJEPA t(min) | AgentJEPA lm | Baseline t(min) | Baseline lm |")
print("|---:|---:|---:|---:|---:|")
bs = {e[0]: e for e in b if len(e) == 3}
js = {e[0]: e for e in j if len(e) == 3}
for s in sorted(set(bs) | set(js)):
    je, be = js.get(s), bs.get(s)
    print(f"| {s} | {je[1]/60:.0f} | {je[2]:.3f} |" if je else f"| {s} | | |", end="")
    print(f" {be[1]/60:.0f} | {be[2]:.3f} |" if be else " | |")
fj = [e for e in j if len(e) == 4]
fb = [e for e in b if len(e) == 4]
if fj and fb:
    print(f"\n**Final (equal wall-clock {fj[0][1]/3600:.1f} h):** AgentJEPA lm {fj[0][2]:.3f} @ step {fj[0][0]} vs "
          f"Baseline lm {fb[0][2]:.3f} @ step {fb[0][0]}")
    # equal-step comparison: baseline eval nearest to the JEPA's final step
    near = min((e for e in b if len(e) == 3), key=lambda e: abs(e[0] - fj[0][0]))
    print(f"\n**Equal steps:** AgentJEPA {fj[0][2]:.3f} @ {fj[0][0]} vs Baseline {near[2]:.3f} @ {near[0]}")

if len(sys.argv) > 1:
    r = json.load(open(sys.argv[1]))
    keys = ["step", "ce_swe", "ce_agent", "ce_reasoning",
            "swe_well_formed", "swe_tool", "swe_subcmd", "swe_target", "swe_exact", "swe_n",
            "agent_well_formed", "agent_tool", "agent_subcmd", "agent_target", "agent_exact", "agent_n"]
    names = list(r)
    print("\n### Greedy-decoding tool-call eval (held-out)\n")
    print("| metric | " + " | ".join(n.split("/")[1] for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(r[n].get(k)) for n in names) + " |")
