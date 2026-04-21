from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms.gepa import GEPA
from deepeval.prompt.prompt import Prompt
from dotenv import load_dotenv

from generator import make_generator_callback
from goldens import GOLDENS
from metrics import build_metrics
from models import get_generator_model, get_rewriter_model, model_labels
from run_logging import (
    log_report,
    log_run_config,
    wrap_callback,
    wrap_metrics,
    wrap_rewriter,
)

load_dotenv()


ITERATIONS = 6
PARETO_SIZE = 4
MINIBATCH_SIZE = 4
INITIAL_PROMPT = "Answer the following question."


def main():
    labels = model_labels()
    metrics = wrap_metrics(build_metrics())
    callback = wrap_callback(make_generator_callback(get_generator_model()))

    initial_prompt = Prompt(text_template=INITIAL_PROMPT)

    optimizer = PromptOptimizer(
        model_callback=callback,
        metrics=metrics,
        optimizer_model=get_rewriter_model(),
        algorithm=GEPA(
            iterations=ITERATIONS,
            pareto_size=PARETO_SIZE,
            minibatch_size=MINIBATCH_SIZE,
        ),
    )
    wrap_rewriter(optimizer)
    log_run_config(
        labels=labels,
        initial_prompt=INITIAL_PROMPT,
        n_goldens=len(GOLDENS),
        iterations=ITERATIONS,
        pareto_size=PARETO_SIZE,
        minibatch_size=MINIBATCH_SIZE,
    )

    print("Starting GEPA prompt optimization...")
    print(f"  Generator : {labels['generator']}")
    print(f"  Judge     : {labels['judge']}")
    print(f"  Rewriter  : {labels['rewriter']}")
    print(f"  Goldens   : {len(GOLDENS)}")
    print()

    best_prompt = optimizer.optimize(
        prompt=initial_prompt,
        goldens=GOLDENS,
    )

    log_report(optimizer.optimization_report)

    print("\n--- Optimization complete ---")
    print(f"Best prompt:\n{best_prompt.text_template}")


if __name__ == "__main__":
    main()
