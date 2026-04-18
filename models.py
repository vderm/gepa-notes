import os
from dotenv import load_dotenv
from deepeval.models import OllamaModel

load_dotenv()

_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Produces answers to questions
generator_model = OllamaModel(
    model="gemma4:e2b",
    base_url=_BASE_URL,
    temperature=0.7,
)

# Analyzes/critiques outputs — used as the metric judge
analyzer_model = OllamaModel(
    model="gemma4:e4b",
    base_url=_BASE_URL,
    temperature=0.0,
)


def get_judge_model():
    """Returns the final judge model. Toggle USE_GPT_JUDGE=true to use GPT-4o-mini."""
    if os.getenv("USE_GPT_JUDGE", "false").lower() == "true":
        # Requires OPENAI_API_KEY to be set
        return "gpt-4o-mini"
    return OllamaModel(
        model="gemma4:e4b",
        base_url=_BASE_URL,
        temperature=0.0,
    )
