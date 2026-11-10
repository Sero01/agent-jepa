"""Compare eval curves of several runs (runs/<name>/log.jsonl) and their decoding evals.

Usage: python scripts/compare.py [--runs base jepa jepa_light] [eval_results.json ...]  -> prints markdown
The first run in --runs is the reference (baseline).
"""
import argparse
import json
import os


def evals(path):
    out, final = {}, None
    for l in open(path):
        j = json.loads(l)
        if "eval" in j:
            out[j["step"]] = (j["t"], j["eval"]["lm"])
        if "final_eval" in j:
            final = (j["step"], j["t"], j["final_eval"]["lm"])
    return out, final


def at_time(ev, t):
    """lm of the last eval at or before wall-clock t (seconds)."""
    best = None
    for s in sorted(ev):
        if ev[s][0] <= t:
            best = (s, ev[s][1])
    return best


ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["base", "jepa", "jepa_light"])
ap.add_argument("results", nargs="*")
a = ap.parse_args()
runs = [r for r in a.runs if os.path.exists(f"runs/{r}/log.jsonl")]
E = {r: evals(f"runs/{r}/log.jsonl") for r in runs}

print("### Held-out action-token loss (val repos), every eval\n")
print("| step | " + " | ".join(f"{r} t(min) | {r} lm" for r in runs) + " |")
print("|---:|" + "---:|---:|" * len(runs))
for s in sorted(set().union(*[E[r][0] for r in runs])):
    row = []
    for r in runs:
        e = E[r][0].get(s)
        row.append(f"{e[0]/60:.0f} | {e[1]:.3f}" if e else " | ")
    print(f"| {s} | " + " | ".join(row) + " |")

ref = runs[0]
print("\n**Final (equal wall-clock):** " + "; ".join(
    f"{r} {E[r][1][2]:.3f} @ step {E[r][1][0]}" for r in runs if E[r][1]))
print("\n**Equal steps (vs %s eval nearest the run's final step):**" % ref)
for r in runs[1:]:
    if not E[r][1]:
        continue
    fs = E[r][1][0]
    ns = min(E[ref][0], key=lambda s: abs(s - fs))
    print(f"- {r} {E[r][1][2]:.3f} @ {fs} vs {ref} {E[ref][0][ns][1]:.3f} @ {ns}")
print("\n**Equal wall-clock at intermediate times (%s lm at the same minute):**" % ref)
for r in runs[1:]:
    pts = []
    for s, (t, lm) in sorted(E[r][0].items()):
        b = at_time(E[ref][0], t)
        if b:
            pts.append(f"{t/60:.0f}min {lm:.3f} vs {b[1]:.3f}")
    print(f"- {r}: " + ", ".join(pts))

if a.results:
    R = {}
    for f in a.results:
        R.update(json.load(open(f)))
    keys = ["step", "ce_swe", "ce_agent", "ce_reasoning",
            "swe_well_formed", "swe_tool", "swe_subcmd", "swe_target", "swe_exact", "swe_n",
            "agent_well_formed", "agent_tool", "agent_subcmd", "agent_target", "agent_exact", "agent_n"]
    names = list(R)
    print("\n### Greedy-decoding tool-call eval (held-out)\n")
    print("| metric | " + " | ".join(n.split("/")[1] for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(R[n].get(k)) for n in names) + " |")
