# GEPA: The Big Idea

## What problem are we solving?

Fine-tuning and RL (GRPO/RLVR) are powerful — but expensive:

- Require **thousands of rollouts** to learn anything
- Compress a full trajectory into a single number: `reward = 0.0`
- The update (∇θ) is opaque — you can't read it or reason about it

---

## GEPA's thesis

> **Language is a richer learning medium than scalar rewards.**

Instead of compressing what went wrong into a number, GEPA passes the full trace to a reflector LLM that explains what went wrong *in plain English* — then uses that explanation to rewrite the prompt.

```
RL:    trajectory (2000 tokens) → reward = 0.0 → ∇θ (opaque)

GEPA:  trajectory → "The model failed because it didn't extract
        the price before the discount. Add an instruction to
        always parse the base price first." → new_prompt
```

---

## The result

| | RL (GRPO) | GEPA |
|---|---|---|
| Rollouts needed | ~1,000+ | ~5–10 |
| Output of optimizer | gradient (unreadable) | an improved prompt (readable) |
| Avg improvement over baseline | — | +10% over GRPO, +10% over MIPROv2 |

**35× fewer rollouts. Better results. Prompts you can actually read and edit.**

---

## In this repo

We're using [deepeval](https://docs.confident-ai.com/)'s implementation of GEPA.
The entry point is [optimize.py](../optimize.py).

Three models collaborate:

| Role | Model var | Does what |
|---|---|---|
| **Generator** | `GENERATOR_MODEL` | Runs the current prompt on each example |
| **Judge** | `JUDGE_MODEL` | Scores the output and explains why it failed |
| **Rewriter** | `REWRITER_MODEL` | Reads the traces and proposes a better prompt |


## References

- **Paper** :: *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*
- **Accepted** :: ICLR 2026 (Oral) — UC Berkeley, Stanford, MIT, Databricks
- **Links** :: [Project Page](https://gepa-ai.github.io/gepa/) | [arXiv](https://arxiv.org/abs/2507.19457)
