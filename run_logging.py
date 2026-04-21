import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import deepeval.optimizer.scorer.scorer as _scorer_module
from deepeval.dataset.golden import Golden
from deepeval.metrics import BaseMetric
from deepeval.optimizer.types import OptimizationReport
from deepeval.prompt.prompt import Prompt

ENABLED = os.getenv("GEPA_LOG_RUN", "false").lower() == "true"
_LOG_DIR = Path(os.getenv("GEPA_LOG_DIR", "runs"))

# Single log file for the lifetime of this process
_log_path: Path | None = None


def _log_file() -> Path:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _LOG_DIR / f"run_{ts}.jsonl"


def _get_log_path() -> Path:
    global _log_path
    if _log_path is None:
        _log_path = _log_file()
        print(f"  Log       : {_log_path}")
    return _log_path


def log_run_config(
    labels: dict,
    initial_prompt: str,
    n_goldens: int,
    iterations: int,
    pareto_size: int,
    minibatch_size: int,
) -> None:
    """Writes a config record as the first line of the log file."""
    if not ENABLED:
        return
    _append({
        "event": "config",
        "models": labels,
        "initial_prompt": initial_prompt,
        "n_goldens": n_goldens,
        "gepa": {
            "iterations": iterations,
            "pareto_size": pareto_size,
            "minibatch_size": minibatch_size,
        },
    })


def _append(record: dict) -> None:
    path = _get_log_path()
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Generator callback wrapper
# ---------------------------------------------------------------------------

def wrap_callback(callback: Callable[[Prompt, Golden], str]) -> Callable[[Prompt, Golden], str]:
    """Logs each generator call: prompt text, input question, and output answer."""
    if not ENABLED:
        return callback

    def wrapped(prompt: Prompt, golden: Golden) -> str:
        output = callback(prompt, golden)
        _append({
            "event": "generate",
            "prompt": prompt.text_template,
            "input": golden.input,
            "output": output,
        })
        return output

    return wrapped


# ---------------------------------------------------------------------------
# Metric (judge) wrapper
#
# copy_metrics() creates fresh instances before each evaluation, so patching
# instance methods doesn't survive. Instead we patch _measure_no_indicator /
# _a_measure_no_indicator in the scorer module — every copy flows through those.
# ---------------------------------------------------------------------------

def wrap_metrics(metrics: list[BaseMetric]) -> list[BaseMetric]:
    """
    Installs module-level patches on the scorer's measure helpers so that
    every judge call — even on copy_metrics() clones — is logged.
    No-ops when GEPA_LOG_RUN is false.
    """
    if not ENABLED:
        return metrics

    _patch_scorer_module()
    return metrics


_scorer_patched = False


def _patch_scorer_module() -> None:
    global _scorer_patched
    if _scorer_patched:
        return
    _scorer_patched = True

    original_measure = _scorer_module._measure_no_indicator
    original_a_measure = _scorer_module._a_measure_no_indicator

    def patched_measure(metric, test_case):
        result = original_measure(metric, test_case)
        _append({
            "event": "judge",
            "metric_name": getattr(metric, "name", metric.__class__.__name__),
            "input": getattr(test_case, "input", None),
            "actual_output": getattr(test_case, "actual_output", None),
            "score": getattr(metric, "score", None),
            "reason": getattr(metric, "reason", None),
        })
        return result

    async def patched_a_measure(metric, test_case):
        result = await original_a_measure(metric, test_case)
        _append({
            "event": "judge",
            "metric_name": getattr(metric, "name", metric.__class__.__name__),
            "input": getattr(test_case, "input", None),
            "actual_output": getattr(test_case, "actual_output", None),
            "score": getattr(metric, "score", None),
            "reason": getattr(metric, "reason", None),
        })
        return result

    _scorer_module._measure_no_indicator = patched_measure
    _scorer_module._a_measure_no_indicator = patched_a_measure


# ---------------------------------------------------------------------------
# Rewriter wrapper
# ---------------------------------------------------------------------------

def wrap_rewriter(optimizer) -> None:
    """
    Patches the rewriter inside an already-configured PromptOptimizer to log
    the feedback text and the before/after prompt for every rewrite attempt.
    Must be called after PromptOptimizer.__init__ (which builds the rewriter).
    """
    if not ENABLED:
        return

    rewriter = optimizer.algorithm._rewriter
    if rewriter is None:
        return

    original_rewrite = rewriter.rewrite
    original_a_rewrite = rewriter.a_rewrite

    def patched_rewrite(module_id, old_prompt, feedback_text):
        new_prompt = original_rewrite(module_id, old_prompt, feedback_text)
        _append({
            "event": "rewrite",
            "feedback": feedback_text,
            "prompt_before": old_prompt.text_template,
            "prompt_after": new_prompt.text_template,
            "changed": old_prompt.text_template != new_prompt.text_template,
        })
        return new_prompt

    async def patched_a_rewrite(module_id, old_prompt, feedback_text):
        new_prompt = await original_a_rewrite(module_id, old_prompt, feedback_text)
        _append({
            "event": "rewrite",
            "feedback": feedback_text,
            "prompt_before": old_prompt.text_template,
            "prompt_after": new_prompt.text_template,
            "changed": old_prompt.text_template != new_prompt.text_template,
        })
        return new_prompt

    rewriter.rewrite = patched_rewrite
    rewriter.a_rewrite = patched_a_rewrite


# ---------------------------------------------------------------------------
# Post-run report dump
# ---------------------------------------------------------------------------

def log_report(report: OptimizationReport) -> None:
    """
    Writes the full optimization report as a single JSON record: all candidate
    prompts, their pareto scores, the mutation lineage, and accepted/rejected
    iterations with before/after scores.
    """
    if not ENABLED:
        return

    # Build a flat map of id -> prompt text
    prompts = {
        pid: snap.prompts.get("__default__", next(iter(snap.prompts.values()))).text_template
        for pid, snap in report.prompt_configurations.items()
    }

    # Annotate each candidate as accepted or rejected
    accepted_ids = {it.child for it in report.accepted_iterations}
    candidates = []
    for pid, text in prompts.items():
        pareto = report.pareto_scores.get(pid)
        candidates.append({
            "id": pid[:8],
            "parent_id": (report.parents.get(pid) or "")[:8] or None,
            "prompt": text,
            "pareto_scores": pareto,
            "pareto_mean": round(sum(pareto) / len(pareto), 4) if pareto else None,
            "status": "best" if pid == report.best_id
                      else "accepted" if pid in accepted_ids
                      else "root" if report.parents.get(pid) is None
                      else "rejected",
        })

    iterations = [
        {
            "parent_id": it.parent[:8],
            "child_id": it.child[:8],
            "score_before": round(it.before, 4),
            "score_after": round(it.after, 4),
            "delta": round(it.after - it.before, 4),
        }
        for it in report.accepted_iterations
    ]

    _append({
        "event": "report",
        "best_id": report.best_id[:8],
        "candidates": candidates,
        "accepted_iterations": iterations,
    })
