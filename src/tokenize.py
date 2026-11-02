from collections.abc import Iterable
from typing import cast

from torch import Tensor

from llm_sdk import Small_LLM_Model

from .args_json_validator import Function, Prompt


def encode_input_func(
    model: Small_LLM_Model,
    function_def: Iterable[Function],
    prompt: Prompt,
) -> Tensor:
    function_def = list(function_def)
    model_input = (
        "You are a function-calling assistant.\n"
        "Select the best matching function from the definitions.\n"
        f"Available functions:{function_def}\n"
        f"User request: {prompt.prompt}\n"
        "Respond with exactly one function name from the definitions.\n"
        "Do not include explanations or JSON formatting.\n"
        "Function name: "
    )
    return cast(Tensor, model.encode(model_input))


def encode_input_params(
    model: Small_LLM_Model,
    gen_func: str,
    prompt: Prompt,
    params: dict[str, dict[str, str]],
) -> Tensor:
    model_input = (
        "You are extracting arguments for a function call.\n"
        f"User request: {prompt.prompt}\n"
        f"Selected function: {gen_func}\n"
        f"Parameter schema: {params}\n"
        "The schema describes parameter names and types, not values.\n"
        "Extract the actual values from the user request.\n"
        "Return one valid JSON object containing all required parameters.\n"
        "Use JSON numbers for number types and "
        "JSON strings for string types.\n"
        "Do not output type descriptions, explanations, or Markdown.\n"
        "JSON arguments:\n"
    )
    return cast(Tensor, model.encode(model_input))
