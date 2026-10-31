from collections.abc import Iterable

from llm_sdk import Small_LLM_Model
from torch import Tensor

from .args_json_validator import Function, Prompt


def encode_input(
    model: Small_LLM_Model,
    function_def: Iterable[Function],
    prompt: Prompt,
) -> Tensor:
    function_def = list(function_def)
    model_input = (
        "You are a function-calling assistant.\n"
        "Select the best matching function from the definitions.\n\n"
        f"Available functions:\n{function_def}\n\n"
        f"User request: {prompt.prompt}\n\n"
        "Return only a valid JSON object containing:\n"
        '- "prompt": the original user request, unchanged\n'
        '- "name": the selected function name\n'
        '- "parameters": the function arguments with correct names and types\n'
        "Only include tokens for the exact output, no explanations"
    )
    return model.encode(model_input)
