# Crossover, Mutation, and the Pareto Pool

---

## The three operations

GEPA has a genetic algorithm structure. Each iteration does one of:

1. **Mutation** — take one parent from the Pareto front, propose a new child prompt
2. **Crossover (Merge)** — take two parents from the Pareto front, synthesize a child that combines their strengths

In our setup (single-module, single prompt), crossover is less prominent — the main driver is mutation.

---

## Mutation

```python
parent = sample(pareto_front)
minibatch = sample(GOLDENS, k=MINIBATCH_SIZE)     # 5 examples
traces = generator(parent_prompt, minibatch)       # run the generator
new_prompt = rewriter(parent_prompt, traces, ancestor_lessons)
child = new_prompt
```

The rewriter proposes one targeted change per iteration. Examples:
- "Add a rule: always extract the base price before applying discounts"
- "Remove the instruction to show reasoning — it causes verbosity"
- "Add a note: if no answer can be determined, return empty string"

Each mutation is **informed by failure diagnosis**, not random perturbation.

---

## Crossover

For multi-module systems, crossover takes two parents that evolved different modules:

```
Parent A: evolved the extraction step heavily
Parent B: evolved the formatting step heavily

Merge → best extraction (from A) + best formatting (from B)
       + rewriter synthesizes a coherent combined prompt
```

This yields ~+5% extra improvement when the two lineages have diverged enough. If they're too similar, the merge child is no better than either parent.

---

## The Pareto Front — how children are accepted

Each child is scored on the full validation set (all goldens). The result is a **vector** of per-example scores, not a single number.

```python
PARETO_SIZE = 3   # max candidates on the Pareto front (optimize.py)
```

**Acceptance rule:** a child joins the Pareto front if it is **not dominated** by any existing member.

`candidate_A` dominates `candidate_B` if:
- `score_A[i] >= score_B[i]` for **all** examples
- `score_A[i] > score_B[i]` for **at least one** example

A child with a *lower mean score* can still be accepted as long as no existing front member beats it on every example simultaneously.

---

## Why Pareto selection matters

Greedy selection (keep only the best by mean score) collapses the search to a single strategy.

Pareto selection keeps **specialist candidates** alive:

| Candidate | Correctness | Conciseness | Mean | On front? |
|---|---|---|---|---|
| A (verbose, accurate) | 0.95 | 0.40 | 0.68 | ✓ (correctness specialist) |
| B (terse, sometimes wrong) | 0.55 | 0.90 | 0.73 | ✓ (conciseness specialist) |
| C (balanced) | 0.80 | 0.75 | 0.78 | ✓ |
| D (worse than C on all) | 0.75 | 0.65 | 0.70 | ✗ (dominated by C) |

Greedy selection would only keep C. Pareto keeps A, B, and C — multiple lineages evolve in parallel, and the best overall emerges from their competition.

---

## Cheap rejection before expensive validation

From [optimize.py](../optimize.py) + deepeval internals:

```
generator(minibatch=5) → judge(minibatch=5)     # ~5 calls — cheap
  → if score doesn't improve:
      discard immediately                         # no full evaluation

  → if promising:
      generator(all_goldens) → judge(all_goldens) # full validation
        → check Pareto dominance
        → add to front if accepted
```

Most mutations are rejected early. Full validation (all 17 goldens in our tricky set) only happens for candidates that showed promise on the minibatch.

---

## Parameters at a glance

From [optimize.py](../optimize.py):

| Parameter | Value | What it controls |
|---|---|---|
| `ITERATIONS` | 8 | Total mutation/crossover steps |
| `PARETO_SIZE` | 3 | Max candidates kept on the Pareto front |
| `MINIBATCH_SIZE` | 5 | Examples shown to rewriter per iteration |
| `INITIAL_PROMPT` | `"Answer the following question."` | Starting point for evolution |

With 8 iterations and 5 minibatch examples: ~40 generator calls + 8 rewriter calls + conditional full validations. Far cheaper than RL's thousands of rollouts.
