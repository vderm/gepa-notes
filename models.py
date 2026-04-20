import os

from deepeval.models import OllamaModel
from dotenv import load_dotenv

load_dotenv()

_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")


def _is_openai(name: str) -> bool:
    return any(name.startswith(p) for p in _OPENAI_PREFIXES)


def _make_model(env_var: str, default: str, temperature: float):
    """
    Returns an OllamaModel for local models, or a plain model-name string for
    OpenAI models (deepeval accepts strings for its native OpenAI integration).
    Which backend is used is determined solely by the model name in .env.
    """
    name = os.getenv(env_var, default)
    if _is_openai(name):
        return name
    return OllamaModel(model=name, base_url=_BASE_URL, temperature=temperature)


def _model_label(env_var: str, default: str) -> str:
    name = os.getenv(env_var, default)
    return name if _is_openai(name) else f"{name} (Ollama)"


def get_generator_model():
    return _make_model("GENERATOR_MODEL", "gemma4:e2b", temperature=0.7)


def get_judge_model():
    return _make_model("JUDGE_MODEL", "gemma4:e2b", temperature=0.0)


def get_rewriter_model():
    return _make_model("REWRITER_MODEL", "gemma4:e2b", temperature=0.0)


def model_labels() -> dict:
    return {
        "generator": _model_label("GENERATOR_MODEL", "gemma4:e2b"),
        "judge": _model_label("JUDGE_MODEL", "gemma4:e2b"),
        "rewriter": _model_label("REWRITER_MODEL", "gemma4:e2b"),
    }
