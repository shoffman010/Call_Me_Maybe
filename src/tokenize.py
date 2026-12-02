from collections.abc import Iterable
from typing import Protocol

from .args_json_validator import Function, Prompt


class TokenIdRow(Protocol):
    """Describe the encoded row operation used to obtain token IDs."""

    def tolist(self) -> list[int]:
        """Return the token IDs in this row."""


class EncodedInput(Protocol):
    """Describe row access on the SDK's batched token IDs."""

    def __getitem__(self, index: int, /) -> TokenIdRow:
        """Return the token ID row at the given batch index."""


class ModelSDK(Protocol):
    """Describe the public SDK methods used during generation."""

    def encode(self, text: str, /) -> EncodedInput:
        """Encode prompt text as a batch of token IDs."""

    def decode(self, ids: list[int], /) -> str:
        """Decode token IDs into text."""

    def get_logits_from_input_ids(
        self, input_ids: list[int], /
    ) -> list[float]:
        """Return next-token scores indexed by token ID."""


def encode_input_func(
    model: ModelSDK,
    function_def: Iterable[Function],
    prompt: Prompt,
) -> EncodedInput:
    """Encode the user prompt and function definitions for name selection."""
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
    model: ModelSDK,
    prompt: Prompt,
    selected_function: Function,
) -> EncodedInput:
    """Encode the user prompt and selected schema for argument generation."""
    if {"source_string", "regex", "replacement"}.issubset(
        selected_function.parameters
    ):
        keys = ", ".join(selected_function.parameters)
        system = (
            "Extract arguments for a regex substitution. "
            f"Return only a JSON object with string keys {keys}. "
            "The regex should match each occurrence individually. "
            "The replacement is the exact text inserted at one match. "
            "Preserve quoted literals. A named symbol means one character "
            "per match unless the user specifies a repeat count. "
            'For example, replacing vowels with asterisks uses "*". '
            "Start the response with an opening brace."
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
