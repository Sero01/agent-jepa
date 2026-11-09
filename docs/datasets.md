# Datasets

## Used for training

| Kind | Dataset | Teacher | License | Used | Why |
|---|---|---|---|---|---|
| agentic (SWE) | [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) `tool` split | **Claude 3.7 Sonnet** driving SWE-agent | MIT | 2,500 resolved trajectories (66k steps) for train; 203 trajectories from **3 held-out repos** for val | Real executed coding-agent trajectories: bash + `str_replace_editor` + `submit`, success-filtered |
| agentic (general tools, real CoT) | [lambda/hermes-agent-reasoning-traces](https://huggingface.co/datasets/lambda/hermes-agent-reasoning-traces) | **Kimi-K2.5** and **GLM-5.1** | Apache-2.0 | 1,500 + 1,500 trajectories (29k steps) | Raw `<think>` reasoning before each tool call, with real tool execution |
| reasoning (real CoT) | [Jackrong/DeepSeek-V4-Distill-8000x](https://huggingface.co/datasets/Jackrong/DeepSeek-V4-Distill-8000x) | **DeepSeek-V4-Flash** | MIT | all 7.7k | Raw chain-of-thought from an open-weight frontier model |
| reasoning (summarized) | [nohurry/Opus-4.6-Reasoning-3000x-filtered](https://huggingface.co/datasets/nohurry/Opus-4.6-Reasoning-3000x-filtered), [TeichAI/Claude-Opus-4.6-Reasoning-887x](https://huggingface.co/datasets/TeichAI/Claude-Opus-4.6-Reasoning-887x) | Claude Opus 4.6 | Apache-2.0 (card) | all ~3.2k | Claude-style structured reasoning, but summarized (see below) |

Final mix: **105,880 training samples / 64M tokens**. About 62% are SWE agent steps, 27% general agent steps and 10% reasoning traces.

## Can we get frontier models' *reasoning tokens*? (survey, 2026-11)

**Not from closed models.** Anthropic, OpenAI and Google APIs do not return raw chain-of-thought. Claude's `display` setting returns either a *summary* or *omitted* text plus a signature, and OpenAI and Gemini return reasoning *summaries*. So every "Claude/GPT/Gemini reasoning" dataset holds summaries or post-hoc reconstructions. We confirmed this by sampling rows: e.g. `armand0e/claude-fable-5-claude-code` has `"thinking": ""` plus a signature, and the GPT-5.6 Codex trace sets have no reasoning text.

**Real raw reasoning comes from open-weight frontier teachers.** Ranked candidates (all verified via the HF API, none gated):

| # | Dataset | Teacher | Size | License | Type |
|---|---|---|---|---|---|
| 1 | lambda/hermes-agent-reasoning-traces | Kimi-K2.5, GLM-5.1 | 14.7k trajs, 1.1 GB | apache-2.0 | agentic ✅ used |
| 2 | open-athena/GLM-5.3-tmax-swesmith-k8-traces-2026.10 | GLM 5.3 (max effort) | 35k attempts, 1.5 GB | other | agentic SWE-smith with `reasoning_content` + pass/fail |
| 3 | TeichAI/DeepSeek-v4-Pro-Agent | DeepSeek V4 Pro | 4k sessions | none declared | agentic coding |
| 4 | beyoru/kimi-k3-distillation | Kimi K3 | 4.3k | other (non-commercial) | mixed reasoning |
| 5 | greghavens/kimi-k3-coding-and-debugging-traces | Kimi K3 | 582 trajs | cc-by-4.0 | agentic coding |
| 6 | zake7749/deepseek-v4-pro-agent-tool-calling-trajectory | DeepSeek V4 Pro | 284 convs | none declared | tool calling |
| 7 | Jackrong/DeepSeek-V4-Distill-8000x | DeepSeek-V4-Flash | 7.7k | MIT | reasoning ✅ used |
| 8 | angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k | Claude Opus 4.6/4.7 | 8.7k | apache-2.0 | summarized reasoning |

**Avoid:** "Fable-5 / Mythos" mega-sets with reconstructed CoT, e.g. `kelexine/fable-5-sft-traces`, whose CoT was added after the fact and looks GPT-written. Also avoid sets whose `<think>` blocks contain unfilled templates.

**Best next upgrade:** add `open-athena/GLM-5.3-…swesmith…` filtered to `passed==True`. It is the same task family as our SWE-smith data but adds raw reasoning before each action.

## License / ToS note

Anthropic, OpenAI and Google terms restrict using outputs to build competing models, and an uploader's MIT/Apache tag does not override that. This repo is non-commercial research on a 13M model. Don't ship a commercial model trained on the Claude-derived subsets without checking those terms.
