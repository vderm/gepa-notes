from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams
from models import get_judge_model


def build_metrics():
    """Build GEval metrics using the configured judge model."""
    judge = get_judge_model()

    correctness = GEval(
        name="Correctness",
        criteria=(
            "Evaluate whether the actual output is appropriate given the input and expected output. "
            "If the expected output is empty or null, the model should return an empty response or "
            "say it cannot answer — any invented or hallucinated content must be penalized heavily. "
            "If the expected output is a real answer, the actual output should be correct and accurate."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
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
