# GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning

**Paper:** *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*
**Accepted:** ICLR 2026 (Oral) — UC Berkeley, Stanford, MIT, Databricks
**Links:** [Project Page](https://gepa-ai.github.io/gepa/) | [arXiv](https://arxiv.org/abs/2507.19457)

---

## Overview

GRPO/RLVR methods require thousands of rollouts to learn new tasks. GEPA's thesis: the interpretable nature of language is a richer learning medium than policy gradients derived from sparse scalar rewards. GEPA (Genetic-Pareto) is a prompt optimizer that uses natural language reflection to learn high-level rules from trial and error.

**Key results:**
- Outperforms GRPO by 10% avg, up to 20%, using up to **35x fewer rollouts**
- Outperforms MIPROv2 (leading prompt optimizer) by 10%+ across two LLMs
- Generates prompts that are on average **33% shorter** than MIPROv2
- GEPA's instruction-only optimization outperforms MIPROv2's joint instruction + few-shot optimization

---

## Core Idea: Language as a Learning Medium

RL compresses a full trajectory into a scalar:

```
trajectory (2000 tokens) → reward = 0.0 → ∇θ
```

GEPA passes the full trace to a reflector LLM:

```
trajectory → "The agent retrieved the wrong passage because it didn't
specify the year in the query. Add an instruction to always include
temporal constraints." → new_prompt
```

| | RL | GEPA |
|---|---|---|
| Input to optimizer | `reward = 0.0` | Full trace: question, reasoning chain, tool calls, wrong answer, why metric failed |
| Output of optimizer | gradient ∇θ (opaque) | *"Add instruction: always decompose multi-hop questions into sub-questions before retrieving"* |
| Rollouts to learn this | ~1,000+ | ~5–10 |

**ASI (Actionable Side Information):** The key concept. The evaluator returns not just a score but everything it knows about *why* the score is what it is — compiler errors, profiler output, failed test names, reasoning chain diagnostics. This is the text-space analogue of a gradient — it tells you *direction*, not just magnitude.

**Lessons accumulate across generations.** Each mutation inherits a curated "lessons learned" summary from its entire ancestor lineage, so the reflector has full context of everything that's been tried.

---

## The Algorithm: Three Moving Parts

### 1. Reflective Mutation (main loop)

```python
pareto_front = {candidate_A, candidate_B, ...}
parent = sample(pareto_front)
minibatch = sample(trainset, k=10)           # small — 10 examples is sufficient
traces = execute(parent, minibatch)          # full trajectories
new_prompt = reflection_lm(
    current_prompt=parent,
    traces=traces,                           # what happened
    ancestor_lessons=parent.lineage_summary, # what we've learned so far
)
child = {**parent, target_module: new_prompt}
```

`k=10` is intentional — the reflector extracts *qualitative* patterns ("it always fails when the question contains negation"), not statistical estimates. RL needs large `k` for a reliable gradient; GEPA needs just enough examples to surface failure modes.

The meta-prompt sent to the reflector looks roughly like:

```
You are optimizing a prompt for a system. Here is the current prompt:
<current_prompt>

Here are recent rollout trajectories (inputs, outputs, reasoning chains, tool calls, errors):
<trace_1>: input=..., output=..., reasoning=..., score=0, feedback="failed to decompose multi-hop"
<trace_2>: input=..., output=..., tool_calls=[...], score=1

Here are accumulated lessons from ancestor prompts in this lineage:
<ancestor_lessons>

Based on these observations, diagnose the failures and propose an improved prompt.
Return: new_prompt, key_observations, changes_made.
```

### 2. Pareto-Based Candidate Selection

There is no single scalar fitness. Each candidate gets a **score vector** over the validation set:

```
candidate_A: [1, 1, 0, 1, 0, 1, 1, 0]   # per-example scores
candidate_B: [1, 0, 1, 0, 1, 1, 0, 1]   # different examples
candidate_C: [1, 1, 1, 1, 1, 1, 1, 1]   # dominates both → removes them
```

`c_A` Pareto-dominates `c_B` if `s_A[i] >= s_B[i]` for all `i`, strictly greater for at least one.

**Acceptance rule:** a new mutant joins the Pareto front if it is not dominated by any existing member. It can have a *lower mean score* than the current best and still be accepted — as long as it wins on at least one example nobody else wins on.

This keeps specialist candidates alive (e.g. excels at geometry but not algebra), preventing mode collapse toward a single strategy. Contrast with greedy selection: narrow search tree that gets stuck vs. broad, diverse tree where multiple strategies coevolve.

### 3. System-Aware Merge (crossover)

For compound systems with multiple LLM modules, merge combines two Pareto-optimal candidates from different lineages:

```
Parent A lineage: evolved retriever heavily, touched reasoner once
  → retriever_v7, reasoner_v2, formatter_v1

Parent B lineage: left retriever alone, evolved reasoner heavily
  → retriever_v1, reasoner_v9, formatter_v4

Merge rule: for each module, take from whichever parent evolved it more
  → retriever_v7 (from A), reasoner_v9 (from B), formatter_v4 (from B)

Then: reflection_lm(parent_A_traces, parent_B_traces) → synthesize merged prompt
```

The merge is "system-aware" because it tracks *which modules were actually modified* in each lineage, not just which parent has the higher overall score. This prevents a good retriever from being discarded because its paired reasoner was mediocre.

Merge yields ~+5% additional improvement but is sensitive to timing — if the two lineages haven't diverged enough, the merge child is no better than either parent.

### Full Loop (pseudocode)

```python
population = [seed_candidate]      # each candidate = dict of {module_name: prompt_text}
pareto_front = {seed_candidate}    # scored on valset

for iteration in range(budget):
    if should_merge():             # periodically
        A, B = sample_two(pareto_front)
        child = merge_operator(A, B)
    else:
        parent = sample_one(pareto_front)
        minibatch = sample(trainset, k=10)
        traces = execute(parent, minibatch)
        new_prompt = reflection_lm(parent, traces, ancestor_lessons)
        child = {**parent, target_module: new_prompt}

    child_scores = evaluate(child, valset)
    if not dominated(child_scores, pareto_front):
        pareto_front.add(child)

return argmax(mean_score, pareto_front)
```

---

## LLMs in GEPA

There are exactly two built-in LLM roles, plus an optional user-provided judge.

| Role | API name | Called when | Typical choice |
|---|---|---|---|
| Worker | `task_lm` | Every rollout, every example | Cheap/fast — the model being optimized |
| Reflector | `reflection_lm` | Once per iteration | Strongest available — quality matters |
| Judge | user-defined in `evaluate()` | Every rollout (optional) | Whatever fits your task |

The asymmetry is intentional: `task_lm` runs ~10× per iteration (once per minibatch example), `reflection_lm` runs once. You can afford a much stronger/more expensive reflector without it dominating cost.

```python
gepa.optimize(
    task_lm="openai/gpt-4.1-mini",   # worker
    reflection_lm="openai/gpt-5",    # reflector/mutator
    ...
)
```

The same `reflection_lm` handles both mutation and merge — there is no separate merge LLM.

---

## When the Judge Runs

The judge (your metric inside `evaluate()`) runs in two phases per iteration:

**Phase 1 — Minibatch evaluation (training signal)**
After the worker runs on the ~10 minibatch examples. Scores each one and produces feedback text (ASI). Passed to the reflector. Happens every iteration.

**Phase 2 — Valset evaluation (Pareto gating)**
After a mutation produces a child candidate. Runs the worker + judge on the full validation set to get the per-example score vector for Pareto front inclusion. This is the expensive step.

**Key optimization:** valset evaluation only happens if the child first passes a minibatch acceptance check. If the mutant doesn't improve on the minibatch, it's discarded immediately.

```
worker(minibatch) → judge(minibatch)           # always — ~10 calls
  → if promising:
      worker(valset) → judge(valset)           # conditional — N_val calls
        → update Pareto front
reflection_lm(traces + scores)                 # always — 1 call
```

Most mutations are cheap to reject. The expensive full-valset evaluation is amortized across only the candidates that actually showed promise.

---

## Practical Details

- `pip install gepa` — MIT licensed
- Native DSPy integration: `dspy.GEPA`
- Works with any LiteLLM-compatible model (API-only, no weights needed)
- Used in production at Shopify, Databricks (90x cheaper than baseline), Dropbox

### GEPAAdapter Interface

To plug in your own system, implement two methods:

```python
class MyAdapter(GEPAAdapter):
    def evaluate(self, candidate, batch) -> EvaluationBatch:
        # run your system with candidate prompts on batch
        # return scores + feedback text (ASI) per example
        ...

    def make_reflective_dataset(self, evaluation_batch) -> ReflectiveDataset:
        # package traces into format for the reflector
        # include: inputs, outputs, reasoning chains, tool calls, errors, scores
        ...
```

---

## When to Use GEPA

**Sweet spot:**
- Expensive rollouts (tool calls, retrieval, code execution)
- Scarce labeled data
- API-only models (can't fine-tune weights)
- Multi-module compound systems

**Where RL/fine-tuning may still win:**
- Data-abundant regimes with cheap rollouts
- Tasks requiring weight-space generalization beyond what prompts can express

**Complementary:** The BetterTogether/mmGRPO recipe — GEPA first for prompt optimization, then RL for additional weight-space gains.

---

## Presentation Outline (5 slides + demo)

| Slide | Title | Time |
|---|---|---|
| 1 | The Problem — GRPO sample inefficiency, 35x gap | 1 min |
| 2 | The Core Idea — language as a learning medium, ASI vs scalar reward | 2 min |
| 3 | The Algorithm — mutation, Pareto selection, merge | 2 min |
| 4 | Results — +10% over GRPO, +10% over MIPROv2, learning curves | 1 min |
| 5 | When to use / Limitations | 1 min |
| Demo | AIME quickstart — run live, show evolved prompt | 5–10 min |

The demo is the strongest part: the evolved prompts are surprisingly detailed and insightful ("Key Observations," "Practical Strategy" sections), making the "LLM learned from traces" story concrete and tangible.
