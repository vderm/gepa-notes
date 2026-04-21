import os

from deepeval.models import OllamaModel
from deepeval.models.base_model import DeepEvalBaseLLM
from dotenv import load_dotenv

load_dotenv()

_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4")


def _is_openai(name: str) -> bool:
    return any(name.startswith(p) for p in _OPENAI_PREFIXES)


def _is_mlx(name: str) -> bool:
    # HuggingFace repo ids always contain a slash; Ollama names never do
    return "/" in name


class MlxModel(DeepEvalBaseLLM):
    def __init__(self, repo_id: str, temperature: float = 0.0):
        self._repo_id = repo_id
        self._temperature = temperature
        self._model = None
        self._tokenizer = None
        super().__init__(repo_id)

    def load_model(self):
        from mlx_lm import load
        self._model, self._tokenizer = load(self._repo_id)
        return self

    def _apply_chat_template(self, prompt: str) -> str:
        """
        Wraps the prompt in the model's chat template if available.
        Uses a system message to suppress chain-of-thought and enforce
        plain-text / JSON output, which is required for deepeval's judge calls.
        """
        if not hasattr(self._tokenizer, "apply_chat_template"):
            return prompt
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "When asked to return JSON, output valid JSON only with no preamble, "
                    "no markdown fences, and no chain-of-thought reasoning."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        return self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate(self, prompt: str, *args, **kwargs) -> tuple[str, float]:
        from mlx_lm import generate
        formatted = self._apply_chat_template(prompt)
        output = generate(
            self._model,
            self._tokenizer,
            prompt=formatted,
            max_tokens=512,
        )
        # Return a tuple to match OllamaModel's (text, token_count) convention
        # so generator.py's `output, _ = model.generate(...)` works unchanged.
        return output, 0.0

    async def a_generate(self, prompt: str, *args, **kwargs) -> tuple[str, float]:
        # MLX Metal compute graph is not thread-safe — must run on the main thread.
        # Calling synchronously here is safe because deepeval's async scorer
        # runs in an event loop on the main thread (not a worker thread).
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self._repo_id


def _make_model(env_var: str, default: str, temperature: float):
    """
    Returns the right model object based solely on the name in .env:
      - HuggingFace repo (contains '/') → MlxModel
      - OpenAI prefix (gpt-, o1, o3, o4)  → plain string (deepeval native)
      - anything else                      → OllamaModel
    """
    name = os.getenv(env_var, default)
    if _is_openai(name):
        return name
    if _is_mlx(name):
        return MlxModel(repo_id=name, temperature=temperature)
    return OllamaModel(model=name, base_url=_BASE_URL, temperature=temperature)


def _model_label(env_var: str, default: str) -> str:
    name = os.getenv(env_var, default)
    if _is_openai(name):
        return name
    if _is_mlx(name):
        return f"{name} (MLX)"
    return f"{name} (Ollama)"


def get_generator_model():
    return _make_model("GENERATOR_MODEL", "gemma4:e2b", temperature=0.7)


def get_judge_model():
    return _make_model("JUDGE_MODEL", "gemma4:e2b", temperature=0.0)


def get_rewriter_model():
    return _make_model("REWRITER_MODEL", "gemma4:e2b", temperature=0.0)


def model_labels() -> dict:
    return {
        "generator": _model_label("GENERATOR_MODEL", "gemma4:e2b"),
        "judge":     _model_label("JUDGE_MODEL",     "gemma4:e2b"),
        "rewriter":  _model_label("REWRITER_MODEL",  "gemma4:e2b"),
    }
