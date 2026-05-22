# How Prompts Evolve

---

## Starting point

In [optimize.py](../optimize.py):

```python
INITIAL_PROMPT = "Answer the following question."
```

That's it. Four words. GEPA will evolve this into something much more specific — without any human-written examples or rules.

---

## What the rewriter sees each iteration

The rewriter receives:
1. The current prompt text
2. Every trace from the minibatch: `{input, output, score, judge_reason}`
3. A **lineage summary** — lessons accumulated from all ancestor prompts

It produces: a new prompt, key observations, and a changelog.

The rewriter's meta-prompt (inside deepeval's GEPA):
```
You are optimizing a prompt. Here is the current prompt:
<current_prompt>

Here are recent rollout traces:
<trace_1>: input=..., output=..., score=0.1, feedback="failed to apply discount"
<trace_2>: input=..., output=..., score=0.9, feedback="correct and concise"

Diagnose failures and propose an improved prompt.
```

---

## What evolved prompts look like

After several iterations, prompts grow in specificity. A real evolved prompt might look like:

```
Answer the following question accurately and concisely.

Key rules:
- When a price and a discount percentage are both present, calculate
  the final price after applying the discount.
- Return only the final value (e.g. "$96"), not intermediate steps.
- If the question cannot be answered from the provided information,
  return an empty response — do not guess.
```

Lessons accumulate: each generation inherits what worked *and* what failed from its full ancestor lineage.

---

## Correctness vs. Conciseness trade-off

The two metrics pull in opposite directions:

| Prompt style | Correctness | Conciseness |
|---|---|---|
| "Show all your reasoning steps" | ↑ (less hallucination) | ↓ (verbose) |
| "Return only the final value" | ↓ (less context) | ↑ (tight) |
| "Think step by step, then output only the answer" | ↑ | ↑ (balanced) |

Because the Pareto front keeps *both* prompt types alive, GEPA explores this trade-off space rather than collapsing to one extreme. The final answer ([optimize.py:61](../optimize.py#L61)) picks `argmax(mean_score)` across the Pareto front — the prompt with the best average across all metrics and all examples.

---

## Minibatch size controls signal quality

```python
MINIBATCH_SIZE = 5   # in optimize.py
```

The rewriter only needs a handful of examples to extract qualitative failure patterns. It asks: *"what failure mode keeps appearing?"* — not *"what is the exact gradient?"*

RL needs large batches to average out noise. GEPA needs just enough examples to surface a pattern.
