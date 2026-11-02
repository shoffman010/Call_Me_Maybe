from collections.abc import Iterable

from llm_sdk import Small_LLM_Model
from torch import Tensor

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
        "Return only the following JSON output:"
        '"the selected functions name"'
    )
    return model.encode(model_input)

def encode_input_params(
    model: Small_LLM_Model,
    gen_func: str,
    prompt: Prompt,
    params: dict | dict[str, dict]
) -> Tensor:
    model_input = (
        "You are a function-calling assistant.\n"
        f"Selected function:{gen_func}\n"
        f"User request: {prompt.prompt}\n"
        "key is type of the value. multiple parameters are separated by ,"
        "Return only the following JSON output:"
        f"{params}"
    )
    return model.encode(model_input)
