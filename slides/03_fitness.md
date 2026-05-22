# Fitness: Why GEPA Isn't RL

---

## RL compresses everything into a scalar

```
question: "What is the price after the 20% discount?"
model output: "$120"          ← wrong, forgot to apply discount
expected:     "$96"

reward = 0.0
gradient = ∇θ                 ← opaque weight update
```

The optimizer sees only `0.0`. It doesn't know:
- Was it a math error? A parsing error? A hallucination?
- Did the model understand the question at all?
- What would have made the output correct?

To average out noise, RL needs hundreds or thousands of rollouts.

---

## GEPA passes the full trace

The judge doesn't just return a score — it returns **why**:

```
input:          "Price: $120.00 (was $150, save 20%)"
output:         "$120"
expected:       "$96"
correctness:    0.1
judge reason:   "The model returned the listed price, not the discounted
                 price. It failed to apply the 20% reduction."
```

This is called **Actionable Side Information (ASI)** — the text-space analogue of a gradient. It tells the rewriter the *direction* to change the prompt, not just the magnitude of failure.

---

## Multi-metric scoring (no single number)

In our setup, each output gets scored on **two dimensions**:

| Example | Correctness | Conciseness |
|---------|-------------|-------------|
| ex_1    | 0.9         | 0.3         |
| ex_2    | 0.1         | 0.9         |
| ex_3    | 0.8         | 0.8         |

There is no weighted sum. Each candidate is a **vector of scores**, one per example. The Pareto front keeps candidates that are best in at least one dimension — see [slide 05](05_crossover_mutation.md) for how this shapes selection.

---

## In our metrics

From [metrics.py](../metrics.py):

```python
correctness = GEval(
    name="Correctness",
    criteria="Evaluate whether the actual output is appropriate given
              the input and expected output...",
    evaluation_params=[INPUT, ACTUAL_OUTPUT, EXPECTED_OUTPUT],
)

conciseness = GEval(
    name="Conciseness",
    criteria="Is the actual output focused and free of unnecessary
              padding, repetition, or filler?",
    evaluation_params=[INPUT, ACTUAL_OUTPUT],
)
```

A prompt that writes long, detailed explanations might score high on Correctness but low on Conciseness. Both candidates can coexist on the Pareto front.
