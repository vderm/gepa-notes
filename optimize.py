import os

from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms.gepa import GEPA
from deepeval.prompt.prompt import Prompt
from dotenv import load_dotenv

from generator import make_generator_callback
from goldens import GOLDENS
from metrics import build_metrics
from models import generator_model, get_rewriter_model
from run_logging import wrap_callback, wrap_metrics

load_dotenv()


def main():
    use_gpt = os.getenv("USE_GPT_JUDGE", "false").lower() == "true"
    rewriter = get_rewriter_model()
    rewriter_label = "gpt-4o-mini" if use_gpt else os.getenv("REWRITER_MODEL", "gemma4:e2b")
    judge_label = "gpt-4o-mini" if use_gpt else os.getenv("JUDGE_MODEL", "gemma4:e2b")

    metrics = wrap_metrics(build_metrics())
    callback = wrap_callback(make_generator_callback(generator_model))

    initial_prompt = Prompt(
        text_template="Answer the following question.",
    )

    optimizer = PromptOptimizer(
        model_callback=callback,
        metrics=metrics,
        optimizer_model=rewriter,
        algorithm=GEPA(
            iterations=3,
            pareto_size=2,
            minibatch_size=4,
        ),
    )

    print("Starting GEPA prompt optimization...")
    print(f"  Generator : {os.getenv('GENERATOR_MODEL', 'gemma4:e2b')}")
    print(f"  Judge     : {judge_label}")
    print(f"  Rewriter  : {rewriter_label}")
    print(f"  Goldens   : {len(GOLDENS)}")
    print()

    best_prompt = optimizer.optimize(
        prompt=initial_prompt,
        goldens=GOLDENS,
    )

    print("\n--- Optimization complete ---")
    print(f"Best prompt:\n{best_prompt.text_template}")


if __name__ == "__main__":
    main()
