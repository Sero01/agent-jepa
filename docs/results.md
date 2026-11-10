# Results: AgentJEPA vs. NTP baseline (first overnight run, 2026-11-10)

**TL;DR — negative result.** At 13.4M parameters and 2.4 CPU-hours per run, adding the JEPA
objectives (intent-JEPA + world-JEPA + SIGReg, all at weight α=1, λ=0.1) made the model *worse* at
its actual job — predicting the expert's next tool call — than the same network trained with plain
next-token prediction (the **baseline**). It loses at equal wall-clock *and* at equal steps, and the
gap does not close over training. The JEPA losses themselves trained fine (no collapse), so the
mechanism works; it just did not transfer into better actions in this regime. A lighter-weighted
follow-up (`runs/jepa_light`, α=0.1, λ=0.05, JEPA on ≤8 samples/batch) is running — see bottom.

## Setup

| | |
|---|---|
| Model | same 13.41M-param transformer for both runs (d=320, 5 heads, 2+4+2 layers, vocab 8192, ctx 1024) |
| Data | 105,880 training samples: SWE-smith (Claude 3.7 Sonnet fixing real repos), hermes agent traces (Kimi/GLM tool use), reasoning traces (DeepSeek / Claude). See [datasets.md](datasets.md) |
| "Expert" | the teacher model whose next action is in the data; "correct" = the model chose what the expert chose |
| Baseline | `--jepa 0`: loss = cross-entropy on action tokens only |
| AgentJEPA | `--jepa 1 --alpha 1.0 --lam 0.1`: same CE + intent-JEPA + world-JEPA + SIGReg (see [design.md](design.md)) |
| Budget | 2.4 h wall-clock each, CPU only (i7-1370P, 14 threads, fp32), token budget 8192/step |
| Validation | 5,581 samples from 3 repositories never seen in training |
| Memory | both runs under `ajepa.memguard` (kill if free RAM < 1.5 GB or RSS > 6.5 GB); peak 4.67 GB (JEPA), 3.32 GB (base); no kills |

Throughput: AgentJEPA 1,442 tok/s (5.48 s/step), baseline 2,388 tok/s (3.34 s/step). The extra
target-encoder pass + SIGReg cost ~40% speed, so the baseline gets ~64% more steps in the same time.

## Held-out action-token loss (lower is better)

| step | AgentJEPA t(min) | AgentJEPA lm | Baseline t(min) | Baseline lm |
|---:|---:|---:|---:|---:|
| 250 | 21 | 5.295 | 13 | 4.470 |
| 500 | 44 | 4.550 | 27 | 4.036 |
| 750 | 68 | 4.203 | 41 | 3.760 |
| 1000 | 91 | 4.018 | 55 | 3.585 |
| 1250 | 114 | 3.887 | 70 | 3.429 |
| 1500 | 137 | 3.824 | 83 | 3.312 |
| 1750 | | | 97 | 3.234 |
| 2000 | | | 111 | 3.150 |
| 2250 | | | 125 | 3.099 |
| 2500 | | | 139 | 3.075 |

**Equal wall-clock (2.4 h):** AgentJEPA 3.854 @ step 1577 vs baseline **3.116** @ step 2585.
**Equal steps:** AgentJEPA 3.824 @ 1500 vs baseline **3.312** @ 1500. The step-matched gap is
0.43–0.51 nats from step 500 onward — not shrinking.

## Greedy-decoding tool-call eval (held-out repos)

Prompt = state up to `<|act|>`; greedy-decode until `<|eoa|>`; parse the tool call and compare to the
expert's. Checkpoints = `best.pt` of each run (JEPA step 1500, baseline step 2500 — i.e. equal wall-clock).

| metric | AgentJEPA | Baseline |
|---|---:|---:|
| teacher-forced CE, SWE | 3.641 | **2.998** |
| teacher-forced CE, agent | 3.853 | **2.972** |
| teacher-forced CE, reasoning | 5.502 | **4.478** |
| SWE: well-formed call | **89.8%** | 80.5% |
| SWE: right tool | 72.9% | **73.7%** |
| SWE: right sub-command | 58.5% | **62.7%** |
| SWE: right target / exact call | 8.5% | **15.3%** |
| Agent: well-formed call | 81.9% | **88.6%** |
| Agent: right tool | 36.2% | **43.8%** |
| Agent: exact call | 0.0% | **2.9%** |
| n (SWE / agent) | 118 / 105 | 118 / 105 |

(For SWE, "target" = same editor command+path or same full bash command line; with these models it
coincided with exact match.)

### What the outputs look like

- Both models learned the *format* of tool calls and the common moves (`view` a file, run
  `python reproduce_error.py`).
- The JEPA model falls back on generic, partly hallucinated calls — e.g. it predicts
  `view /testbed/src/core/core/core/test_cases.py` for unrelated states and `terminal: ls -la` for
  browser-tool episodes.
- The baseline is more context-sensitive: inside a browser episode it predicts `browser_snapshot`
  (right family, wrong exact tool), and it picks plausible test-file paths.
- Neither is anywhere near a usable agent: ~15% exact next-action match on SWE and ~3% on the
  much more varied general-agent set.

## Interpretation

1. **JEPA competes with NTP at this scale.** With α=1 the embedding-prediction losses take a large
   share of the gradient and of a tiny model's capacity, at the expense of the token-level skill that
   tool calls need (exact paths, exact commands). This matches LLM-JEPA, which reports gains only
   with a *small* JEPA weight and at far larger scale.
2. **The JEPA heads did learn.** World-JEPA MSE fell to 0.013 and SIGReg kept target embeddings
   near-isotropic (stat 4.7 vs 8.4 for the untrained heads in the baseline) — no collapse. So the
   failure is "doesn't help", not "broken".
3. **Why the LeWorldModel story doesn't transfer directly.** LeWorldModel's ~15M-param success is in
   low-dimensional continuous control where JEPA *is* the model and actions are chosen by planning
   (CEM/MPC) in latent space. Text agents must emit exact discrete strings; NTP trains that directly.
   We used JEPA only as an auxiliary loss and never planned in latent space.
4. **Compute caveat.** Each run saw only ~12–21M tokens on a laptop CPU. Conclusions are about this
   regime; a ~100× budget could change the picture.

## Next experiments

- **`runs/jepa_light`** (running): α=0.1, λ=0.05, JEPA on ≤8 samples/batch — tests whether a light
  auxiliary signal helps or at least doesn't hurt.
- Warm-start: train NTP first, add JEPA late (JEPA as a regulariser, not a co-objective).
- Use the world model for what it is good at: score/rerank K sampled candidate actions by predicted
  next-observation embedding (latent lookahead), instead of only using it as a training loss.
- More compute (GPU) before drawing conclusions about scale.

Reproduce: `bash scripts/run_all.sh` then `python scripts/compare.py runs/eval_results.json`.
