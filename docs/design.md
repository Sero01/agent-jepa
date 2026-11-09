# AgentJEPA: design of a tiny JEPA agent model

## Goal

A model in the **~15M-parameter class** that runs the *decision step* of a coding agent. Given a task, the recent history and the latest tool output, it emits a short reasoning trace and the next tool call. It is trained on CPU overnight. On top of plain imitation it uses JEPA objectives to learn (a) what kind of action fits a state and (b) what an action will do.

## Data → samples

Every assistant turn `t` of an agent trajectory becomes one training sample:

```
main sequence  : <|task|> TASK <|hist|> CALL_{t-k..t-1} <|obs|> OBS_{t-1} <|pa|> <|act|> ACTION_t <|eoa|> <|po|>
action target  : <|act|> ACTION_t <|emb|>                 (encoded alone, as in LLM-JEPA)
world target   : <|obs|> OBS_t <|emb|>                    (encoded alone; the *next* observation)
```

Token budgets: task 192, history of previous tool calls 160, last observation 288 (head + tail with a `<|trunc|>` marker), action 320 (the thought is trimmed from the front so the tool call itself is always kept), next observation 128. Maximum length is 1024.

Reasoning traces (question → `<think>…</think>` answer) use the same layout with an empty history and observation and **no world target**.

Split: validation trajectories come from **held-out repositories**, so no code base is shared between train and val.

## Model

Decoder-only transformer: RMSNorm, RoPE, SwiGLU, tied input/output embeddings, causal SDPA attention, BPE vocabulary of 8192 trained on the corpus.

```
prelude (2 blocks) → core (4 blocks, looped `loops` times with a loop-index embedding) → coda (2 blocks) → RMSNorm
```

`loops=1` is a plain 8-layer transformer. `loops>1` gives TRM-style recurrent depth at no extra parameter cost.

JEPA heads, used only in training and free at inference:

| head | input | output | inspired by |
|---|---|---|---|
| `enc_proj` | hidden state at `<|emb|>` of a target segment | latent `z ∈ R^256` | LeWM BN projector |
| `pred_act` | hidden at `<|pa|>` (has seen the state only) | predicted `z` of the action | LLM-JEPA `[PRED]` tokens |
| `pred_obs` | hidden at `<|po|>` (has seen state + action) | predicted `z` of the next observation | LeWM action-conditioned predictor |

Each head is `Linear(d, 2d) → BatchNorm → GELU → Linear(2d, 256)`.

## Loss

```
L = CE(action tokens + <|eoa|>)                                 # imitation
  + α · [ MSE(pred_act(h_pa), z_act) + MSE(pred_obs(h_po), z_next) ]   # intent-JEPA + world-JEPA
  + λ · SIGReg([z_act ; z_next])                                 # isotropic-Gaussian anti-collapse
α = 1, λ = 0.1 (LeWM default), 512 random slices
```

* No EMA and no stop-gradient. The encoder, predictors and LM share one backbone and train end to end (LeWM / LLM-JEPA).
* LM loss covers **action tokens only**, not tool outputs: we imitate the policy and do not regress on the environment's tokens. The environment is modeled only in latent space through world-JEPA.

## Training (CPU)

* AdamW (β 0.9/0.95), lr 1.5e-3, wd 0.1, grad clip 1.0.
* **Wall-clock schedule:** warmup over 2% of the time budget, then cosine to 5%, so a run always finishes its schedule in the allotted hours.
* Length-bucketed batches of about 12k padded tokens.
* Run under `ajepa.memguard`, which kills the process tree if system free RAM < 2 GB or the run's RSS exceeds a cap, and keeps Windows awake while the run is going.

## Experiment

Two runs share data, model, schedule, wall-clock budget and threads:

* **AgentJEPA**: `--jepa 1`
* **Baseline**: `--jepa 0` (pure next-token imitation)

The baseline gets roughly 1.4× more optimizer steps in the same wall-clock time, because JEPA needs an extra forward pass over target segments. So this is an *equal-compute* comparison, which is the honest one for a CPU budget.

Metrics on held-out repositories:

1. Action-token cross-entropy / perplexity.
2. **Tool-call accuracy** under greedy decoding: correct tool name (`bash` / `str_replace_editor` / `submit`), correct sub-command (`view` / `create` / `str_replace` / …), and well-formed call.
3. For JEPA: intent and world prediction error, plus SIGReg (embedding health).

## Future work (needs a GPU)

* `--loops 2..4` (TRM recurrence) with deep supervision on the action.
* CEM / best-of-K action reranking with `pred_act` and `pred_obs` (LeWM-style latent planning in action space).
* RL from execution feedback in a sandbox: SWE-smith tasks are executable.
* Scale data to the full SWE-smith + GLM-5.3 SWE traces; distill from open-weight teachers with real CoT.
