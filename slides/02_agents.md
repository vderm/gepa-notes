# The Three Agents

GEPA uses three LLM roles. They are intentionally asymmetric in cost.

---

## Generator — the worker

- Runs the **current candidate prompt** on each input example
- Called ~`MINIBATCH_SIZE` times per iteration (5 in our setup)
- Should be cheap/fast — it's the model being optimized
- Temperature 0.7 (some creativity acceptable)

In [models.py](../models.py): `get_generator_model()` → `GENERATOR_MODEL` env var

In [generator.py](../generator.py):
```python
def callback(prompt: Prompt, golden: Golden) -> str:
    system_text = prompt.text_template or ""
    full_prompt = f"{system_text}\n\nQuestion: {golden.input}"
    output, _ = model.generate(full_prompt)
    return output
```

---

## Judge — the evaluator

- Scores each generator output on **all active metrics**
- Returns a **score (0–1) plus a textual reason** for the score
- Temperature 0.0 (deterministic scoring)
- Called on every example, every iteration

In [metrics.py](../metrics.py) we define two GEval metrics:

| Metric | What it checks |
|---|---|
| **Correctness** | Is the output accurate vs. the expected answer? |
| **Conciseness** | Is the output free of padding and filler? |

The judge's textual reason is the **key signal** — it's what tells the rewriter *why* an output failed, not just *that* it failed.

---

## Rewriter — the reflector

- Called **once per iteration** after the minibatch runs
- Receives: current prompt + all traces (input, output, score, judge reason)
- Proposes an improved prompt using natural language reasoning
- Temperature 0.0 (deterministic mutations)
- This is where you want your **strongest model**

In [optimize.py](../optimize.py):
```python
optimizer = PromptOptimizer(
    model_callback=callback,   # generator
    metrics=metrics,           # judge
    optimizer_model=get_rewriter_model(),  # rewriter
    algorithm=GEPA(...),
)
```

---

## Asymmetry is the point

Generator runs 5× per iteration. Rewriter runs once.  
You can afford a much stronger rewriter without it dominating cost.

```
GENERATOR_MODEL=gemma4:e2b       # fast, cheap
JUDGE_MODEL=gemma4:e2b           # fast, deterministic
REWRITER_MODEL=gpt-4.1           # strongest you can afford
```
