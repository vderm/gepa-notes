from deepeval.dataset.golden import Golden
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.prompt.prompt import Prompt


def make_generator_callback(model: DeepEvalBaseLLM):
    """
    Returns a ModelCallback compatible with PromptOptimizer.

    The callback receives the current prompt (Prompt) and a golden (Golden),
    builds a full prompt string, and returns the generator's response.
    """
    def callback(prompt: Prompt, golden: Golden) -> str:
        system_text = prompt.text_template or ""
        full_prompt = f"{system_text}\n\nQuestion: {golden.input}"
        output, _ = model.generate(full_prompt)
        return output

    return callback
