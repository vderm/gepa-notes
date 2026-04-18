import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from deepeval.dataset.golden import Golden
from deepeval.metrics import BaseMetric
from deepeval.prompt.prompt import Prompt

ENABLED = os.getenv("GEPA_LOG_RUN", "false").lower() == "true"
_LOG_DIR = Path(os.getenv("GEPA_LOG_DIR", "runs"))


def _log_file() -> Path:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _LOG_DIR / f"run_{ts}.jsonl"


# Single file for the lifetime of this process
_log_path: Path | None = None


def _get_log_path() -> Path:
    global _log_path
    if _log_path is None:
        _log_path = _log_file()
        print(f"  Log       : {_log_path}")
    return _log_path


def _append(record: dict) -> None:
    path = _get_log_path()
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def wrap_callback(callback: Callable[[Prompt, Golden], str]) -> Callable[[Prompt, Golden], str]:
    """Wraps a ModelCallback to log each generator call when GEPA_LOG_RUN=true."""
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


def wrap_metrics(metrics: list[BaseMetric]) -> list[BaseMetric]:
    """Wraps each metric's measure/a_measure to log score + reason when GEPA_LOG_RUN=true."""
    if not ENABLED:
        return metrics

    for metric in metrics:
        _patch_metric(metric)

    return metrics


def _patch_metric(metric: BaseMetric) -> None:
    original_measure = metric.measure
    original_a_measure = metric.a_measure

    def patched_measure(test_case, *args, **kwargs):
        result = original_measure(test_case, *args, **kwargs)
        _append({
            "event": "judge",
            "metric": metric.__class__.__name__,
            "name": getattr(metric, "name", None),
            "input": getattr(test_case, "input", None),
            "actual_output": getattr(test_case, "actual_output", None),
            "score": getattr(metric, "score", None),
            "reason": getattr(metric, "reason", None),
        })
        return result

    async def patched_a_measure(test_case, *args, **kwargs):
        result = await original_a_measure(test_case, *args, **kwargs)
        _append({
            "event": "judge",
            "metric": metric.__class__.__name__,
            "name": getattr(metric, "name", None),
            "input": getattr(test_case, "input", None),
            "actual_output": getattr(test_case, "actual_output", None),
            "score": getattr(metric, "score", None),
            "reason": getattr(metric, "reason", None),
        })
        return result

    metric.measure = patched_measure
    metric.a_measure = patched_a_measure
