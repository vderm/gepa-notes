from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams
from models import get_judge_model


def build_metrics():
    """Build GEval metrics using the configured judge model."""
    judge = get_judge_model()

    correctness = GEval(
        name="Correctness",
        criteria="Does the actual output correctly and accurately answer the input question?",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=judge,
        threshold=0.5,
    )

    conciseness = GEval(
        name="Conciseness",
        criteria=(
            "Is the actual output focused and free of unnecessary padding, "
            "repetition, or filler? A concise answer directly addresses the "
            "question without over-explaining."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=judge,
        threshold=0.5,
    )

    return [correctness, conciseness]
