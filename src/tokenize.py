from collections.abc import Iterable

# import json  # Needed by the new parameter prompt below.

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
        "Respond with exactly one function name followed by a newline.\n"
        "Do not include explanations or JSON formatting.\n"
        "Function name: "
    )
    return model.encode(model_input)


def encode_input_params(
    model: Small_LLM_Model,
    prompt: Prompt,
    selected_function: Function,
) -> Tensor:
    if {"source_string", "regex", "replacement"}.issubset(
        selected_function.parameters
    ):
        keys = ", ".join(selected_function.parameters)
        system = (
            "Extract arguments for a regex substitution. "
            f"Return only a JSON object with string keys {keys}. "
            "The regex should match each occurrence individually. "
            "The replacement is the exact text inserted at one match. "
            "Resolve named symbols to the symbol itself, and preserve "
            "quoted literals."
        )
        # Qwen3 chat format with thinking disabled.
        return model.encode(
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{prompt.prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    model_input = (
        "You are extracting arguments for a function call.\n"
        f"Selected function: {selected_function.name}\n"
        f"Function description: {selected_function.description}\n"
        f"Parameter schema: {selected_function.parameters}\n"
        "The schema describes parameter names and types, not values.\n"
        "Extract the actual values from the user request.\n"
        "Return one valid JSON object containing all required parameters.\n"
        "Use JSON numbers for number types and "
        "JSON strings for string types.\n"
        "Do not output type descriptions, explanations, or Markdown.\n"
        f"User request: {prompt.prompt}\n"
        "JSON arguments:\n"
    )

    return model.encode(model_input)
