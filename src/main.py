from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from llm_sdk import Small_LLM_Model

from .argument_decoder import ArgumentDecoder
from .args_json_validator import (
    Function,
    Prompt,
    arg_parser,
    val_functions,
    val_prompt,
)
from .generation_trace import CallTrace, CandidateTrial, RunTrace
from .output import Output
from .token_validation import validate_arguments
from .prompt_encoding import (
    ModelSDK,
    SDKPromptEncoder,
    TextEncoder,
    encode_input_func,
    encode_input_params,
)
from .run_display import RunDisplay
from .trie import TrieNode, advance_node, insert


MAX_ARGUMENT_TOKENS = 128
MODEL_NAME = "Qwen/Qwen3-0.6B"


class ArgumentGenerationError(RuntimeError):
    """The constrained decoder could not produce valid arguments."""


def main(
    *, showcase: bool = True, started_at: float | None = None,
) -> None:
    """Validate CLI inputs, generate function calls, and write the results."""
    started_at = perf_counter() if started_at is None else started_at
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

    display = RunDisplay(len(prompts), len(functions)) if showcase else None

    try:
        model: ModelSDK = Small_LLM_Model(model_name=MODEL_NAME)
    except Exception as err:
        parser.exit(1, f"Could not load the model: {err}\n")
    if display is not None:
        display.model_ready(MODEL_NAME.rsplit("/", 1)[-1])

    encoder: TextEncoder[list[int]] | None = None
    if args.custom_tokenizer:
        try:
            encoder = _load_custom_prompt_encoder(model)
        except Exception as err:
            parser.exit(1, f"Could not load custom tokenizer: {err}\n")

    try:
        output_json = generate_outputs(
            model, prompts, functions, prompt_encoder=encoder,
            display=display,
        )
    except Exception as err:
        parser.exit(1, f"Could not generate function calls: {err}\n")

    try:
        output_json.make_json_file(args.output)
    except (OSError, TypeError, ValueError) as err:
        parser.exit(1, f"Could not write output to {args.output}: {err}\n")
    if display is not None:
        elapsed = perf_counter() - started_at
        display.saved(args.output, len(output_json.calls))
        display.runtime(elapsed)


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
    display: RunDisplay | None = None,
    trace: RunTrace | None = None,
) -> Output:
    """Select a function, generate its arguments, and collect each call."""
    if prompt_encoder is None:
        prompt_encoder = SDKPromptEncoder(model)

    name_trie = TrieNode()
    for function in functions:
        insert(name_trie, function.name)

    output = Output()
    for index, prompt in enumerate(prompts, start=1):
        if display is None:
            print("Prompt:", prompt.prompt)
        else:
            display.prompt(index, prompt.prompt)

        live = trace if trace is not None and trace.publish else None
        if live is not None:
            live.emit("prompt", number=index, total=len(prompts),
                      prompt=prompt.prompt)
        function = _select_function(
            model, prompt_encoder, prompt, functions, name_trie, live=live
        )
        if display is None:
            print("Selected function:", function.name)
            print("Parameter schema:", function.parameters)
        else:
            display.function(function)

        call_trace = (
            trace.start_call(prompt.prompt, function) if trace else None
        )
        try:
            arguments = _generate_arguments(
                model, prompt_encoder, prompt, function, trace=call_trace,
                live=live,
            )
        except ArgumentGenerationError:
            if display is not None:
                display.schema_result(matches=False)
            raise
        if call_trace is not None:
            call_trace.arguments = arguments
        output.add_output(prompt.prompt, function.name, arguments)
        if live is not None:
            live.emit("result", arguments=arguments)
        if display is None:
            print("Validated parameters:", arguments, "\n")
        else:
            display.arguments(arguments)

    return output


def _select_function(
    model: ModelSDK,
    prompt_encoder: TextEncoder[list[int]],
    prompt: Prompt,
    functions: list[Function],
    name_trie: TrieNode,
    *,
    live: RunTrace | None = None,
) -> Function:
    """Generate a trie-constrained name and resolve it to a definition."""
    input_ids = encode_input_func(prompt_encoder, functions, prompt)
    max_name_chars = max(len(function.name) for function in functions)
    name = _generate_function_name(
        model, input_ids, name_trie, max_name_chars, live=live
    )

    for function in functions:
        if function.name == name:
            return function
    raise RuntimeError(f"Unknown function: {name}")


def _generate_function_name(
    model: ModelSDK,
    input_ids: list[int],
    current_node: TrieNode,
    max_name_chars: int,
    *,
    live: RunTrace | None = None,
) -> str:
    """Follow trie edges until the model selects a legal newline."""
    name_parts: list[str] = []
    # A token without a newline consumes at least one character. A final token
    # may consist of just the newline.
    for _ in range(max_name_chars + 1):
        for token_id in _ranked_tokens(
            model, input_ids, live=live, stage="Function name",
            step=len(name_parts) + 1,
        ):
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
    *,
    trace: CallTrace | None = None,
    live: RunTrace | None = None,
) -> dict[str, object]:
    """Accept only tokens that leave a valid prefix of the argument object."""
    input_ids = encode_input_params(prompt_encoder, prompt, function)
    generated_ids: list[int] = []
    generated_text = ""
    decoder = ArgumentDecoder(function.parameters)

    for _ in range(MAX_ARGUMENT_TOKENS):
        step = trace.start_step(generated_text) if trace is not None else None
        ranked = _ranked_tokens(
            model, input_ids, live=live, stage="Arguments",
            step=len(generated_ids) + 1,
        )
        for rank, token_id in enumerate(ranked, 1):
            trial_text = model.decode([*generated_ids, token_id])
            if trial_text == generated_text:
                if step is not None:
                    step.candidates.append(CandidateTrial(
                        rank, token_id, model.decode([token_id]), None,
                        "Decoded text unchanged",
                    ))
                continue

            if step is None:
                status = decoder.status(trial_text)
            else:
                status, reason = decoder.check(trial_text)
                step.candidates.append(CandidateTrial(
                    rank, token_id, model.decode([token_id]), status, reason,
                ))
            if status == "invalid":
                continue

            input_ids.append(token_id)
            generated_ids.append(token_id)
            generated_text = trial_text
            if step is not None:
                step.after = generated_text
                step.parameter = decoder.active_parameter(generated_text)
                if live is not None:
                    live.emit("step", data=asdict(step))
            if status == "complete":
                return _parse_arguments(generated_text, function)
            break
        else:
            raise ArgumentGenerationError("No valid parameter token found")

    raise ArgumentGenerationError("Parameter generation not completed")


def _parse_arguments(text: str, function: Function) -> dict[str, object]:
    """Parse the completed JSON and check the resulting Python values."""
    try:
        arguments = json.loads(text)
    except json.JSONDecodeError as err:
        raise ArgumentGenerationError(
            "Generated parameters are invalid JSON"
        ) from err

    if not isinstance(arguments, dict):
        raise ArgumentGenerationError("Parameters must be a JSON object")

    if not validate_arguments(arguments, function.parameters):
        raise ArgumentGenerationError(
            f"Invalid arguments for {function.name}: {arguments}"
        )
    return arguments


def _ranked_tokens(
    model: ModelSDK,
    input_ids: list[int],
    *,
    live: RunTrace | None = None,
    stage: str = "",
    step: int = 0,
) -> list[int]:
    """Return candidate token IDs in descending model-score order."""
    if live is not None:
        live.emit("inference", stage=stage, step=step, tokens=len(input_ids))
    start = perf_counter() if live is not None else 0.0
    logits = model.get_logits_from_input_ids(input_ids)
    if live is not None:
        elapsed_ms = round((perf_counter() - start) * 1000)
        live.emit("logits", stage=stage, step=step, elapsed_ms=elapsed_ms,
                  vocab_size=len(logits))
    return sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
