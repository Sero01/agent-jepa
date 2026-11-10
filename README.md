# AgentJEPA: tiny JEPA world-model agents

Research notes and code for a **~13M-parameter language model for agentic coding**. It is trained with **JEPA objectives** (LLM-JEPA + LeWorldModel + LeJEPA/SIGReg) on top of next-token imitation of expert agent trajectories, and it trains on a **laptop CPU overnight**.

* 📚 **Research findings:** [`docs/research.md`](docs/research.md) covers JEPA, LeJEPA/SIGReg, LeWorldModel (the 15M JEPA world model), LLM-JEPA, Semantic Tube Prediction, JEPA-Reasoner, HRM/TRM tiny recursive reasoners, and how agentic/reasoning models are trained.
* 🧠 **Model design and rationale:** [`docs/design.md`](docs/design.md)
* 🗂️ **Datasets and the "can we get frontier reasoning tokens?" survey:** [`docs/datasets.md`](docs/datasets.md)
* 📈 **Results:** [`docs/results.md`](docs/results.md). First run is a negative result: at 13M params / 2.4 CPU-h the plain NTP baseline beats AgentJEPA (α=1) on held-out loss and tool-call accuracy (15.3% vs 8.5% exact next SWE action). A light-JEPA follow-up (α=0.1) roughly ties the baseline on behaviour but is still slightly worse on loss and ~30% slower.

## The idea in one picture

```
 state  = task + recent tool calls + last observation ──► [ tiny transformer ] ──► action tokens (thought + tool call)    ← next-token loss
                                                         │  h(<|pa|>) ──pred_act──► ẑ_action  ≈ z_action = Enc(action)   ← intent-JEPA  (LLM-JEPA)
                                                         │  h(<|po|>) ──pred_obs──► ẑ_next    ≈ z_next   = Enc(next obs) ← world-JEPA   (LeWorldModel)
                                                         └─ SIGReg([z_action; z_next]) → N(0, I)                         ← anti-collapse (LeJEPA)
```

The model imitates the expert's next action. It also learns, in latent space, **what kind of move fits the situation** and **what the move will do to the environment**: an action-conditioned world model of the tools. It never has to reconstruct the long, noisy tool outputs token by token.

## Honest scope

Tiny models only beat LLMs in **narrow, closed-world** tasks: TRM on Sudoku/ARC grids, LeWM on Push-T control. A 13M model will not beat frontier LLMs at open-ended software engineering, because it lacks the world knowledge. This repo builds the strongest *per-parameter* agent-decision model we can train overnight on CPU, and it **measures whether the JEPA losses help** against an equal-compute next-token-only baseline. See `docs/design.md` §Experiment.

## Quick start

```bash
pip install -r requirements.txt   # CPU torch is fine
export PYTHONPATH=src

# 1. data (see docs/datasets.md for what each set is)
python -c "from huggingface_hub import snapshot_download as s; \
s('SWE-bench/SWE-smith-trajectories',repo_type='dataset',allow_patterns=['data/tool-*'],local_dir='data/raw/swe_smith'); \
s('lambda/hermes-agent-reasoning-traces',repo_type='dataset',allow_patterns=['data/kimi/*','data/glm-5.1/*'],local_dir='data/raw/hermes_agent'); \
s('Jackrong/DeepSeek-V4-Distill-8000x',repo_type='dataset',allow_patterns=['data/*'],local_dir='data/raw/dsv4_distill'); \
s('nohurry/Opus-4.6-Reasoning-3000x-filtered',repo_type='dataset',local_dir='data/raw/opus46_3000x'); \
s('TeichAI/Claude-Opus-4.6-Reasoning-887x',repo_type='dataset',allow_patterns=['data/*'],local_dir='data/raw/opus46_887x')"

python -m ajepa.prep_data --max-train-trajs 2500 \
  --sharegpt data/raw/hermes_agent/data/kimi/train.parquet data/raw/hermes_agent/data/glm-5.1/train.parquet --max-sharegpt-trajs 1500 \
  --reasoning data/raw/dsv4_distill/data/train.jsonl data/raw/opus46_3000x/distilled_corpus_400k_with_cot-filtered.jsonl \
              data/raw/opus46_887x/data/train-00000-of-00001.parquet

# 2. train under the memory guard (kills the run if free RAM < 1.5 GB or RSS > 4 GB)
python -m ajepa.memguard --min-avail-gb 1.5 --max-rss-gb 4 --log runs/jepa.memguard.log -- \
  python -m ajepa.train --out runs/jepa --jepa 1 --d 320 --n-head 5 --threads 7 --hours 5.5
python -m ajepa.memguard --min-avail-gb 1.5 --max-rss-gb 4 --log runs/base.memguard.log -- \
  python -m ajepa.train --out runs/base --jepa 0 --d 320 --n-head 5 --threads 7 --hours 5.5

# 3. evaluate tool-call accuracy on held-out repositories
python -m ajepa.eval --ckpt runs/jepa/best.pt runs/base/best.pt
```

## Layout

```
src/ajepa/sigreg.py     SIGReg (Epps–Pulley over random 1-D projections), from LeJEPA
src/ajepa/model.py      tiny transformer (+ optional TRM-style looped core) + JEPA heads
src/ajepa/prep_data.py  trajectories → (state, action, next-observation) samples; BPE-8k tokenizer
src/ajepa/train.py      NTP + intent-JEPA + world-JEPA + SIGReg; wall-clock cosine schedule
src/ajepa/eval.py       held-out tool-call accuracy (greedy decoding)
src/ajepa/memguard.py   memory watchdog + keep-awake wrapper
```

## Key references

* Balestriero & LeCun, *LeJEPA* (arXiv 2511.08544) · Maes et al., *LeWorldModel* (arXiv 2603.19312)
* Huang, LeCun, Balestriero, *LLM-JEPA* (arXiv 2509.14252) · *Semantic Tube Prediction* (arXiv 2602.22617)
* Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks* (TRM, arXiv 2510.04871)
* Yang et al., *SWE-smith* (arXiv 2504.21798) · JEPA-Reasoner (arXiv 2512.19171)
