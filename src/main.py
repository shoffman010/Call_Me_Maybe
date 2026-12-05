import json
from pathlib import Path

from llm_sdk import Small_LLM_Model

from .argument_decoder import ArgumentDecoder
from .args_json_validator import (
    Function,
    Prompt,
    arg_parser,
    val_functions,
    val_prompt,
)
from .output import Output
from .token_validation import validate_arguments
from .prompt_encoding import (
    ModelSDK,
    SDKPromptEncoder,
    TextEncoder,
    encode_input_func,
    encode_input_params,
)
from .trie import TrieNode, advance_node, insert


MAX_ARGUMENT_TOKENS = 128


def main() -> None:
    """Validate CLI inputs, generate function calls, and write the results."""
    parser = arg_parser()
    args = parser.parse_args()

    try:
        prompts: list[Prompt] = val_prompt(args.input)
    except (ValueError, OSError) as err:
        parser.error(f"{args.input}: {err}")

    try:
        functions: list[Function] = val_functions(args.functions_definition)
    except (ValueError, OSError) as err:
        parser.error(f"{args.functions_definition}: {err}")

    try:
        model: ModelSDK = Small_LLM_Model()
    except Exception as err:
        parser.exit(1, f"Could not load the model: {err}\n")

    encoder: TextEncoder[list[int]] | None = None
    if args.custom_tokenizer:
        try:
            encoder = _load_custom_prompt_encoder(model)
        except Exception as err:
            parser.exit(1, f"Could not load custom tokenizer: {err}\n")

    try:
        output_json = generate_outputs(
            model, prompts, functions, prompt_encoder=encoder
        )
    except Exception as err:
        parser.exit(1, f"Could not generate function calls: {err}\n")

    try:
        output_json.make_json_file(args.output)
    except (OSError, TypeError, ValueError) as err:
        parser.exit(1, f"Could not write output to {args.output}: {err}\n")


def _load_custom_prompt_encoder(model: ModelSDK) -> TextEncoder[list[int]]:
    """Load the Qwen assets provided by the SDK, with no encoding fallback."""
    from .bpe_tokenizer import QwenBPETokenizer

    accessor = getattr(model, "get_path_to_tokenizer_file", None)
    if not callable(accessor):
        raise RuntimeError("The installed SDK does not expose tokenizer.json")
    return QwenBPETokenizer.from_file(Path(accessor()))


def generate_outputs(
    model: ModelSDK,
    prompts: list[Prompt],
    functions: list[Function],
    *,
    prompt_encoder: TextEncoder[list[int]] | None = None,
) -> Output:
    """Select a function, generate its arguments, and collect each call."""
    if prompt_encoder is None:
        prompt_encoder = SDKPromptEncoder(model)

    name_trie = TrieNode()
    for function in functions:
        insert(name_trie, function.name)

    output = Output()
    for prompt in prompts:
        print("Prompt:", prompt.prompt)

        function = _select_function(
            model, prompt_encoder, prompt, functions, name_trie
        )
        print("Selected function:", function.name)
        print("Parameter schema:", function.parameters)

        arguments = _generate_arguments(
            model, prompt_encoder, prompt, function
        )
        print("Validated parameters:", arguments, "\n")

        output.add_output(prompt.prompt, function.name, arguments)

    return output


def _select_function(
    model: ModelSDK,
    prompt_encoder: TextEncoder[list[int]],
    prompt: Prompt,
    functions: list[Function],
    name_trie: TrieNode,
) -> Function:
    """Generate a trie-constrained name and resolve it to a definition."""
    input_ids = encode_input_func(prompt_encoder, functions, prompt)
    max_name_chars = max(len(function.name) for function in functions)
    name = _generate_function_name(model, input_ids, name_trie, max_name_chars)

    for function in functions:
        if function.name == name:
            return function
    raise RuntimeError(f"Unknown function: {name}")


def _generate_function_name(
    model: ModelSDK,
    input_ids: list[int],
    current_node: TrieNode,
    max_name_chars: int,
) -> str:
    """Follow trie edges until the model selects a legal newline."""
    name_parts: list[str] = []
    # A token without a newline consumes at least one character. A final token
    # may consist of just the newline.
    for _ in range(max_name_chars + 1):
        for token_id in _ranked_tokens(model, input_ids):
            token_text = model.decode([token_id])
            if not token_text:
                continue

            name_part, newline, trailing_text = token_text.partition("\n")
            if trailing_text:
                continue

            next_node = current_node
            if name_part:
                advanced_node = advance_node(current_node, name_part)
                if advanced_node is None:
                    continue
                next_node = advanced_node

            if newline and not next_node.is_terminal:
                continue

            input_ids.append(token_id)
            name_parts.append(name_part)
            current_node = next_node
            if newline:
                return "".join(name_parts)
            break
        else:
            raise RuntimeError("No valid function-name token found")

    raise RuntimeError("Function name not completed")


def _generate_arguments(
    model: ModelSDK,
    prompt_encoder: TextEncoder[list[int]],
    prompt: Prompt,
    function: Function,
) -> dict[str, object]:
    """Accept only tokens that leave a valid prefix of the argument object."""
    input_ids = encode_input_params(prompt_encoder, prompt, function)
    generated_ids: list[int] = []
    generated_text = ""
    decoder = ArgumentDecoder(function.parameters)

    for _ in range(MAX_ARGUMENT_TOKENS):
        for token_id in _ranked_tokens(model, input_ids):
            trial_text = model.decode([*generated_ids, token_id])
            if trial_text == generated_text:
                continue

            status = decoder.status(trial_text)
            if status == "invalid":
                continue

            input_ids.append(token_id)
            generated_ids.append(token_id)
            generated_text = trial_text
            if status == "complete":
                return _parse_arguments(generated_text, function)
            break
        else:
            raise RuntimeError("No valid parameter token found")

    raise RuntimeError("Parameter generation not completed")


def _parse_arguments(text: str, function: Function) -> dict[str, object]:
    """Parse the completed JSON and check the resulting Python values."""
    try:
        arguments = json.loads(text)
    except json.JSONDecodeError as err:
        raise RuntimeError("Generated parameters are invalid JSON") from err

    if not isinstance(arguments, dict):
        raise RuntimeError("Parameters must be a JSON object")

    if not validate_arguments(arguments, function.parameters):
        raise RuntimeError(
            f"Invalid arguments for {function.name}: {arguments}"
        )
    return arguments


def _ranked_tokens(model: ModelSDK, input_ids: list[int]) -> list[int]:
    """Return candidate token IDs in descending model-score order."""
    logits = model.get_logits_from_input_ids(input_ids)
    return sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
