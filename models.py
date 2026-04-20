import os
from dotenv import load_dotenv
from deepeval.models import OllamaModel

load_dotenv()

_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gemma4:e2b")
_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma4:e2b")
_REWRITER_MODEL = os.getenv("REWRITER_MODEL", "gemma4:e2b")

generator_model = OllamaModel(
    model=_GENERATOR_MODEL,
    base_url=_BASE_URL,
    temperature=0.7,
)


def get_judge_model():
    """Returns the judge model. Toggle USE_GPT_JUDGE=true to use GPT-4o-mini instead."""
    if os.getenv("USE_GPT_JUDGE", "false").lower() == "true":
        return "gpt-4o-mini"
    return OllamaModel(
        model=_JUDGE_MODEL,
        base_url=_BASE_URL,
        temperature=0.0,
    )


def get_rewriter_model():
    """Returns the optimizer/rewriter model. Toggle USE_GPT_JUDGE=true for GPT-4o-mini."""
    if os.getenv("USE_GPT_JUDGE", "false").lower() == "true":
        return "gpt-4o-mini"
    return OllamaModel(
        model=_REWRITER_MODEL,
        base_url=_BASE_URL,
        temperature=0.0,
    )
