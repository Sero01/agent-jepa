# JEPA world models, tiny reasoners and agentic models: research notes

*Compiled 2026-11-10. Sources are listed at the end of each section. Numbers are the authors' own unless marked otherwise.*

---

## 0. TL;DR

* **JEPA** (Joint-Embedding Predictive Architecture, LeCun 2022) learns by **predicting the *embedding* of a missing or future part of the input from the embedding of a visible part**. It does not reconstruct pixels or tokens. The bet is that predicting in latent space lets the model ignore unpredictable surface detail and keep the structure that matters.
* The JEPA family's long-standing problem was **representation collapse**: the encoder can map everything to one constant vector and "predict" it perfectly. Older JEPAs (I-JEPA, V-JEPA) fought collapse with heuristics: EMA teacher networks, stop-gradients, careful masking.
* **LeJEPA (Nov 2025)** replaced those heuristics with one principled regularizer, **SIGReg**. SIGReg forces the batch of embeddings toward an **isotropic Gaussian**, which the authors prove is the optimal embedding distribution for downstream probes. That leaves a single hyperparameter (λ) and no EMA or stop-grad.
* **LeWorldModel / LeWM (Mar 2026)** is the "~15M-parameter JEPA world model" you heard about. It is a ViT-tiny encoder (~5M) plus a transformer predictor (~10M), trained **end-to-end from raw pixels** with `L = ‖ẑ_{t+1} − z_{t+1}‖² + 0.1·SIGReg(Z)`. It trains on **one GPU in a few hours** and plans **48× faster** than DINO-WM, which is built on a foundation model. It matches or beats DINO-WM on Push-T and Reacher. It "outperforms large models" on **planning/control in specific environments**, not on language tasks.
* **LLM-JEPA (Sep 2025, ICLR 2026)** brings JEPA to language models. It adds `λ·(1 − cos(Pred(Enc(view₁)), Enc(view₂)))` to the next-token loss, where the views are paired, for example *question ↔ solution*, *NL ↔ code* or *issue ↔ patch*. It gives consistent fine-tuning gains (NL-RX 57→71%, GSM8K +0.7–4 pts, Spider +3) and resists overfitting. The cost is roughly 2× training compute and nothing at inference.
* **Semantic Tube Prediction (Feb 2026, ICML 2026)** is a JEPA-style regularizer that keeps LM hidden-state trajectories close to a straight "tube". The authors report equal performance with about **16× less data**.
* **The small models that beat LLMs at reasoning are not JEPAs.** They are **recursive reasoners**: **HRM** (27M) and **TRM** (7M, Oct 2025). TRM gets 45% on ARC-AGI-1, 8% on ARC-AGI-2 and 87% on Sudoku-Extreme, where frontier LLMs score about 0%. TRM does this by **applying one tiny 2-layer network recursively** with deep supervision. These models are task-specific supervised solvers trained with heavy augmentation, not general reasoners.
* **Design consequence.** A tiny model that "excels at agentic work" has to (1) be **narrow**: one domain and one tool interface, (2) imitate **expert trajectories** with **reasoning traces**, (3) use JEPA to learn **abstract state and action consequences** (a world model of the tools), and (4) optionally get extra **depth from recursion instead of parameters**. Section 7 has the full argument.

---

## 1. JEPA: the idea

LeCun's 2022 position paper *"A Path Towards Autonomous Machine Intelligence"* proposes a modular agent whose core is a **world model** trained as a JEPA:

```
x (context) --Enc--> s_x --Pred(·, action / latent z)--> ŝ_y   ≈   s_y <--Enc-- y (target)
```

* **Generative models** (LLMs, MAE, video diffusion) must predict *every* detail of `y` (every token or pixel), including unpredictable noise.
* **Contrastive models** need negatives, and the number required grows badly with dimension.
* **JEPA** predicts `s_y`, an abstract embedding, so the encoder is free to drop unpredictable detail. The open problem is **collapse**: `Enc(·) = const` gives zero prediction loss.

### Lineage

| Model | Year | Domain | Anti-collapse | Key result |
|---|---|---|---|---|
| I-JEPA (Assran et al.) | 2023 | images | EMA target encoder + stop-grad + multi-block masking | strong linear-probe ImageNet without augmentations |
| V-JEPA (Bardes et al.) | 2024 | video | EMA + stop-grad, feature prediction | motion understanding from masked video |
| V-JEPA 2 / 2-AC | 2025 | video, then robot actions | EMA; action-conditioned predictor fine-tuned on 62 h of robot video | zero-shot pick-and-place via latent planning (MPC + CEM) |
| PLDM (Sobal et al.) | 2025 | world models from pixels | VICReg-style, 6+ loss terms | end-to-end JEPA world model, hard to tune |
| DINO-WM (Zhou et al.) | 2024 | world models | frozen DINOv2 encoder (sidesteps collapse) | strong planning, but 200× more tokens and slow |
| **LeJEPA** | Nov 2025 | images (any) | **SIGReg** (provable, 1 hyperparameter) | 79% IN-1k ViT-H/14; beats DINOv2 transfer on small in-domain data |
| **LeWorldModel** | Mar 2026 | world models from pixels | **SIGReg** | 15M params, 1 GPU, a few hours, 48× faster planning |
| **LLM-JEPA** | Sep 2025 | language | none needed (NTP prevents collapse) + cosine | beats NTP fine-tuning across Llama/Gemma/OLMo/Qwen |
| **Semantic Tube Prediction** | Feb 2026 | language | geodesic "tube" regularizer | ~16× data efficiency (claimed) |
| **JEPA-Reasoner** | Dec 2025 / Jan 2026 | language reasoning | latent reasoner + separate "Talker" decoder | 0.9B model, +149.5% relative 8-shot GSM8K vs coupled baseline |
| ThinkJEPA | Mar 2026 | video + VLM | VLM "thinker" branch guiding JEPA | long-horizon semantic guidance for planning |

---

## 2. LeJEPA and SIGReg (the core trick)

**Paper:** Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv 2511.08544. **Code:** github.com/galilai-group/lejepa (previously rbalestr-lab/lejepa).

### 2.1 Theory

* For linear probes, anisotropic embedding covariance provably increases probe bias and variance (Lemmas 1–2).
* For kNN and kernel probes, *among distributions with a fixed scalar covariance, the isotropic Gaussian uniquely minimizes the integrated squared bias* (Thm 1).
* So the target distribution for embeddings should be **N(0, I)**. Collapse is a maximally non-Gaussian distribution and is ruled out by construction.

### 2.2 SIGReg: Sketched Isotropic Gaussian Regularization

Testing "is this D-dimensional batch Gaussian?" directly suffers from the curse of dimensionality. The **Cramér–Wold theorem** says a distribution is determined by all of its 1-D projections. SIGReg therefore:

1. samples M random unit directions `u_m ∈ S^{D−1}` (resampled every step, seeded identically on all GPUs);
2. projects the batch: `h_m = Z u_m ∈ R^N`;
3. runs the **Epps–Pulley** test on each 1-D projection, comparing the *empirical characteristic function* with N(0,1)'s:

```
EP(h) = N · ∫ w(t) · | (1/N) Σ_n e^{i t h_n}  −  e^{−t²/2} |²  dt ,   w(t) = e^{−t²/2}
SIGReg(Z) = (1/M) Σ_m EP(Z u_m)
```

The integral is a 17-point trapezoid on [0, 3] (the integrand is symmetric). Cost is **O(N·M·T)**, linear in batch and dimension, with no sorting. Gradients are bounded (Thm 4). M = O(D) directions suffice (Thm 5). Minibatch bias is O(1/N), negligible even at N = 16 (Thm 6).

Reference implementation (official library, single process); see `src/ajepa/sigreg.py`:

```python
t   = linspace(0, 3, 17); phi = exp(-t²/2); w = trapezoid_weights(t) * phi
A   = randn(D, M); A /= A.norm(dim=0)            # random directions
x_t = (Z @ A).unsqueeze(-1) * t                    # (N, M, T)
err = (cos(x_t).mean(0) - phi)² + sin(x_t).mean(0)²
SIGReg = ((err @ w) * N).mean()
```

### 2.3 LeJEPA loss

`L = (1−λ)·L_pred + λ·SIGReg`, with `L_pred` = mean squared distance of every view's embedding to the mean of the global-view embeddings, using 2 global and 6–8 local crops. Default **λ = 0.05**. AdamW lr 5e-4, wd 5e-2 (ViT). SIGReg also gives a **training-loss-based model selection signal** that correlates with downstream accuracy, so no probing is needed.

Sources: [arXiv 2511.08544](https://arxiv.org/abs/2511.08544), [code](https://github.com/galilai-group/lejepa)

---

## 3. LeWorldModel (LeWM): the "15M JEPA world model"

**Paper:** Maes, Le Lidec, Scieur, LeCun, Balestriero, *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*, arXiv 2603.19312 (v3 Jun 2026). **Code:** github.com/lucas-maes/le-wm, le-wm.github.io.

### Architecture (~15M trainable)

* **Encoder:** ViT-tiny (patch 14, 12 layers, 3 heads, width 192, ~5M). The latent is the CLS token passed through a **1-layer MLP projector with BatchNorm**. The final ViT LayerNorm alone *prevents SIGReg from being optimized*, so the BN projector matters.
* **Predictor:** transformer (6 layers, 16 heads, 10% dropout, ~10M). It takes a history of N frame latents, uses causal masking and runs autoregressively. **Actions enter through AdaLN at every layer, zero-initialized.** A projector follows it.
* Latent dim 192. A decoder is used for visualization only, never for training.

### Loss (the whole thing)

```
z_t = enc(o_t);   ẑ_{t+1} = pred(z_{≤t}, a_t)
L = ‖ẑ_{t+1} − z_{t+1}‖²  +  λ · SIGReg(Z),   λ = 0.1,  M = 1024 projections
```

No EMA, no stop-gradient, no pretrained encoder, no reconstruction. Everything trains end to end. Tunable loss hyperparameters fall from 6 (PLDM) to 1, and λ is found by bisection. Adding a reconstruction loss *hurts* (96 → 86% on Push-T).

### Planning

MPC with the Cross-Entropy Method. The cost is `‖ẑ_H − enc(o_goal)‖²`. Each iteration samples about 300 action sequences, keeps the top 30 and refits; horizon about 5. Planning takes **under 1 s**, 48× faster than DINO-WM, and uses about 200× fewer tokens.

### Results

* Push-T success: **96%** vs DINO-WM 92% and PLDM 78%. Beats DINO-WM even when DINO-WM gets proprioception.
* Wins Reacher. Slightly behind DINO-WM on OGBench-Cube. Behind on Two-Room, whose intrinsic dimension is too low for a 192-d Gaussian target, so SIGReg is weaker.
* The latent space is physically meaningful: linear probes recover positions (r ≈ 0.97–0.99), there is a "surprise" spike on physically impossible events, and temporal straightening emerges.
* Ablations: predictor dropout 0.1 is important (0 → 78%, 0.1 → 96%). CEM beats gradient planners. Embedding dim needs to be at least ~184.

### Limitations (authors)

Short-horizon planning only, so hierarchy is needed. Needs offline data with coverage. Needs action labels. Fine detail such as angles is not fully kept.

**What it means for us:** LeWM shows that **a ~15M JEPA can be a fast, accurate *action-conditioned world model* when the domain is narrow.** It does *not* show that a tiny JEPA beats LLMs at language reasoning.

Sources: [arXiv 2603.19312](https://arxiv.org/abs/2603.19312), [code](https://github.com/lucas-maes/le-wm)

---

## 4. JEPA for language models

### 4.1 LLM-JEPA (Huang, LeCun, Balestriero; arXiv 2509.14252; ICLR 2026)

* `L = Σ L_NTP + λ · d(Pred(Enc(Text)), Enc(Code))` with `d = 1 − cos`. Cosine is best; plain L2 fails completely (2%); InfoNCE is poor.
* **Enc** = last-layer hidden state of the last token of a view, encoded *alone*.
* **Pred** = *the LLM itself* with k special `[PRED]` tokens appended to the first view (k ∈ {0..4}). No extra network.
* Needs naturally paired views: NL↔regex, question↔SQL, GSM8K question↔solution, paraphrases.
* Cost is about 2–3 forward passes per step. "Loss dropout" (applying JEPA on a random fraction of steps) cuts this to about 1.25×. Inference cost is zero.
* Results (fine-tune, mean of 5 seeds): NL-RX-SYNTH 57.3 → **71.5** (Llama-3.2-1B), GSM8K 32.4 → 36.4, Spider 47.5 → 50.6, Llama-3.1-8B NL-RX 35.8 → 63.6, Qwen3-1.7B GSM8K 44.3 → 45.0. Pretraining from scratch: NL-RX 54.4 → 60.6. More robust to overfitting. Adding the JEPA loss does not hurt NTP.
* Weaknesses: two extra hyperparameters (λ, k) whose optimum varies; the paired-view requirement; ~2× training compute.

Sources: [arXiv 2509.14252](https://arxiv.org/abs/2509.14252), [code](https://github.com/galilai-group/llm-jepa)

### 4.2 Semantic Tube Prediction (Huang, LeCun, Balestriero; arXiv 2602.22617; ICML 2026)

Argues that NTP is local and mixes surface noise with global semantics. Adds a JEPA-style regularizer that keeps the hidden-state trajectory inside a tube around the geodesic, i.e. a straightened trajectory through the sequence. Reported to reach the same performance with about 1/16 of the data. Code is in the llm-jepa repo (`stp.py`). This connects to LeWM's observation of *temporal straightening*.

Sources: [arXiv 2602.22617](https://arxiv.org/abs/2602.22617)

### 4.3 JEPA-Reasoner (arXiv 2512.19171)

Separates **latent reasoning** (a JEPA-trained reasoner that rolls out in continuous latent space) from **token generation** (a separate "Talker"). Token-level errors cannot propagate back into the latent chain. Reported: a 0.9B model gets +149.5% relative on 8-shot GSM8K over a coupled transformer trained on the same data, and holds up better than COCONUT under latent noise. These are the authors' own controlled experiments with no independent replication yet.

Sources: [arXiv 2512.19171](https://arxiv.org/abs/2512.19171)

---

## 5. Tiny models that beat LLMs at reasoning: HRM and TRM

### 5.1 HRM (Hierarchical Reasoning Model, Sapient, 2025, 27M)

Two coupled recurrent modules: a slow high-level planner and a fast low-level worker. Uses a 1-step gradient approximation (fixed-point / IFT argument), ACT halting and deep supervision. ARC-AGI-1 40.3%, Sudoku-Extreme 55%, trained from scratch on about 1000 examples. An independent ARC Prize analysis found that **deep supervision** drives most of the gain (19 → 39%) and the hierarchy matters little.

### 5.2 TRM (Jolicoeur-Martineau, Samsung SAIL Montréal; arXiv 2510.04871)

A single 2-layer network (hidden 512, about 5–7M params) applied recursively to `(x, y, z)`: input, current answer, latent reasoning state.

```python
def latent_recursion(x, y, z, n=6):
    for i in range(n): z = net(x, y, z)   # think
    y = net(y, z)                          # update answer
    return y, z
def deep_recursion(x, y, z, n=6, T=3):
    with torch.no_grad():                  # T-1 cycles without grad
        for _ in range(T-1): y, z = latent_recursion(x, y, z, n)
    y, z = latent_recursion(x, y, z, n)    # 1 cycle with full backprop
    return (y.detach(), z.detach()), output_head(y), Q_head(y)
# deep supervision: up to N_sup=16 improvement steps per example, carrying (y,z), each with its own loss + optimizer step
```

* Effective depth per supervision step = T(n+1)·layers = 42. Up to 16 steps.
* Halting is learned as `BCE(q, y_hat == y_true)` with a single forward pass, simplified from HRM's ACT.
* **EMA 0.999** is crucial (79.9 → 87.4). **Two layers beat four** ("less is more", less overfitting). Full backprop through the last recursion beats the 1-step approximation (56.5 → 87.4).
* Training: AdamW β=(0.9, 0.95), lr 1e-4, wd 1.0 (Sudoku), batch 768, heavy augmentation (1000× per puzzle), 60k epochs. Compute: Sudoku <36 h on one L40S; ARC about 3 days on 4×H100.
* Results: Sudoku-Extreme **87.4%** (LLMs 0%), Maze-Hard **85.3%** (LLMs 0%), ARC-AGI-1 **44.6%**, ARC-AGI-2 **7.8%**. Those beat DeepSeek-R1, o3-mini and Gemini 2.5 Pro, but not Grok-4 (66.7 / 16.0).
* **Caveats:** supervised on the exact task with about 1M augmented samples, compared against zero-shot LLMs. Narrow, fixed-size grid I/O. Not generative and not open-ended.

**Lesson for us:** tiny models win when (a) the task is narrow and fully specified, (b) they get many effective layers of compute through **weight-shared recursion**, and (c) training uses **deep supervision** and strong regularization (EMA, small nets).

Sources: [arXiv 2510.04871](https://arxiv.org/abs/2510.04871), [code](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)

---

## 6. Agentic and reasoning models: how they are trained

* **Agent loop:** observe → think (reasoning trace) → act (tool call) → observe the tool result → repeat until `submit`. In a coding agent (SWE-agent, Claude Code, Codex), actions are shell commands and file edits, and observations are command output and file contents.
* **SFT on expert trajectories** is the standard first stage. Examples: SWE-agent-LM (SWE-smith: 5k Claude 3.7 Sonnet trajectories → Qwen2.5-Coder-32B gets 40% on SWE-bench Verified), OpenThoughts-Agent, Toucan-1.5M, Hermes agent traces. Loss is usually applied **only on assistant tokens**, and only on **successful** trajectories (rejection sampling).
* **RL stage:** verifiable rewards (tests pass), GRPO/PPO on rollouts. Beyond overnight CPU scope.
* **Reasoning models** (o-series, R1, Claude thinking, Kimi-K2 thinking, GLM-5) are trained with RL on verifiable tasks that elicits long CoT, then distilled into smaller models by SFT on the traces.
* **Raw chain of thought is only available from open-weight teachers.** Anthropic, OpenAI and Google APIs return *summarized* or *omitted* thinking. Datasets labelled "Claude Opus reasoning" contain summaries or post-hoc reconstructions. Datasets with real raw CoT come from DeepSeek V4, Kimi K2.5/K3, GLM-5.x and Qwen. (Verified by sampling rows; see `docs/datasets.md`.)
* **Small agentic models** fail mainly on (1) long contexts (they lose track of state), (2) knowing what a tool call will *do*, and (3) recovering from errors. Two of the three are *world-model* problems, which is where JEPA fits.

---

## 7. Can a tiny JEPA "excel at agentic work"? Reasoning it through

**Short honest answer:** a ~15–25M model will not beat frontier LLMs at *general* agentic coding. It lacks the parametric knowledge (APIs, languages, libraries) and the context capacity. The published wins of tiny models are all in **narrow, closed-world domains**: grids, mazes, Push-T. So we aim for a tiny model that is **unusually good per parameter at the decision core of an agent loop in one domain**: given task + history + latest observation, choose the next tool call. We then measure how much JEPA objectives help over plain next-token imitation.

Why each ingredient:

1. **Imitation (NTP on actions) is non-negotiable.** The model must *emit* well-formed tool calls. LLM-JEPA confirms that JEPA is an *auxiliary* loss and that γ=0 (JEPA only) produces nothing usable.
2. **Intent-JEPA (LLM-JEPA view pairing): state → action embedding.** The natural "two views" in an agent trajectory are *(situation)* and *(what the expert did next)*. Predicting the action's *embedding* from the state teaches the model *what kind of move* fits the situation (explore, edit, run tests, submit), separate from surface syntax. LLM-JEPA's largest gains came in exactly this kind of NL → structured-program setting.
3. **World-JEPA (LeWM): (state, action) → next-observation embedding.** This is an action-conditioned latent world model of the *tools*. It predicts what running `pytest` or `grep` will roughly return (an error, a file listing, a passing run) *in latent space*, without having to generate the observation's tokens, which are long, noisy and mostly unpredictable (exact file contents). LeWM's ablation shows that reconstruction hurts, so latent prediction is the right inductive bias here too.
4. **SIGReg on all target embeddings** keeps the latent space isotropic and non-collapsed without EMA teachers. That matters because target and predictor share weights (LLM-JEPA style) and we train end to end (LeWM style).
5. **Recurrent depth (TRM idea), optional:** a shared core block can loop R times, giving more "thinking" layers at the same parameter count. On CPU it costs R× compute in the core, so it is left as a switch (`--loops`) and an experiment for GPU time.
6. **Reasoning traces in the data:** mixing in reasoning traces (thinking → answer) teaches the model to verbalize a plan before acting, as the expert agents do.
7. **Inference-time use of the JEPA heads (cheap planning):** sample K candidate actions, embed each, and rerank by agreement with the intent predictor and/or predicted outcome. This is a LeWM-style planner in action space and is left as future work.

Full design: `docs/design.md`.
