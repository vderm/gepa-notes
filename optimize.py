import os

from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms.gepa import GEPA
from deepeval.prompt.prompt import Prompt
from dotenv import load_dotenv

from generator import make_generator_callback
from goldens import GOLDENS
from metrics import build_metrics
from models import generator_model, get_judge_model
from run_logging import wrap_callback, wrap_metrics

load_dotenv()


def main():
    use_gpt = os.getenv("USE_GPT_JUDGE", "false").lower() == "true"
    optimizer_model = "gpt-4o-mini" if use_gpt else get_judge_model()
    judge_label = "gpt-4o-mini" if use_gpt else "gemma4:e4b (Ollama)"

    metrics = wrap_metrics(build_metrics())
    callback = wrap_callback(make_generator_callback(generator_model))

    initial_prompt = Prompt(
        text_template="Answer the following question.",
    )

    optimizer = PromptOptimizer(
        model_callback=callback,
        metrics=metrics,
        optimizer_model=optimizer_model,
        algorithm=GEPA(
            iterations=3,
            pareto_size=2,
            minibatch_size=4,
        ),
    )

    print("Starting GEPA prompt optimization...")
    print("  Generator : gemma4:e2b (Ollama)")
    print(f"  Judge     : {judge_label}")
    print(f"  Rewriter  : {judge_label}")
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
