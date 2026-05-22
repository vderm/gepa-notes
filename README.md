# gepa

Prompt optimization using [deepeval](https://docs.confident-ai.com/)'s GEPA algorithm — a genetic/Pareto approach that evolves prompts via natural language reflection rather than RL.

See [slides/](slides/) for an overview of the approach.

## Setup

```bash
uv sync
cp .env.example .env  # set model names
```

Configure models in `.env`:

```
GENERATOR_MODEL=gemma4:e2b   # worker — runs the prompt
JUDGE_MODEL=gemma4:e2b       # evaluator — scores outputs
REWRITER_MODEL=gpt-4.1       # reflector — mutates prompts
```

Supports OpenAI (`gpt-*`, `o1`, `o3`, `o4`), Ollama (default), and MLX (HuggingFace repo id with `/`).

## Run

```bash
uv run optimize.py
```

Switch between easy and tricky golden sets in [goldens.py](goldens.py).  
Enable run logging with `GEPA_LOG_RUN=true`, then inspect with `uv run read_run.py`.
