import json

from llm_sdk import Small_LLM_Model

from .args_json_validator import (
    Function,
    Prompt,
    arg_parser,
    val_functions,
    val_prompt,
)
from .output import Output
from .token_validation import (
    json_object_complete,
    string_object_status,
    validate_arguments,
)
from .tokenize import ModelSDK, encode_input_func, encode_input_params
from .trie import TrieNode, advance_node, insert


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

    try:
        output_json = generate_outputs(model, prompts, functions)
    except Exception as err:
        parser.exit(1, f"Could not generate function calls: {err}\n")

    try:
        output_json.make_json_file(args.output)
    except (OSError, TypeError, ValueError) as err:
        parser.exit(1, f"Could not write output to {args.output}: {err}\n")


def generate_outputs(
    model: ModelSDK,
    prompts: list[Prompt],
    functions: list[Function],
) -> Output:
    """Generate and validate the result for each prompt."""
    func_name_trie = TrieNode()
    for function in functions:
        insert(func_name_trie, function.name)

    output_json = Output()

    for prompt in prompts:
        print("Prompt:", prompt.prompt)

        # Stage 1: generate a function name constrained by the trie.
        encoded = encode_input_func(model, functions, prompt)
        input_ids: list[int] = encoded[0].tolist()
        name_parts: list[str] = []
        current_node = func_name_trie
        finished = False

        max_name_tokens = max(len(function.name) for function in functions)
        for _ in range(max_name_tokens + 1):
            logits = model.get_logits_from_input_ids(input_ids)
            candidates = sorted(
                range(len(logits)),
                key=lambda i: logits[i],
                reverse=True,
            )

            for token_id in candidates:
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

                # Commit the token only after checking all its characters.
                input_ids.append(token_id)
                name_parts.append(name_part)
                current_node = next_node
                finished = bool(newline)
                break
            else:
                raise RuntimeError("No valid function-name token found")

            if finished:
                break
        else:
            raise RuntimeError("Function name not completed")

        gen_func = "".join(name_parts)
        print("Selected function:", gen_func)

        selected_function = next(
            (function for function in functions if function.name == gen_func),
            None,
        )
        if selected_function is None:
            raise RuntimeError(f"Unknown function: {gen_func}")

        print("Parameter schema:", selected_function.parameters)

        # Stage 2: inspect unrestricted parameter generation (temporary test).
        encoded_params = encode_input_params(
            model,
            prompt,
            selected_function,
        )
        params_input_ids: list[int] = encoded_params[0].tolist()
        params_generated_ids: list[int] = []

        schema = selected_function.parameters
        string_key = None
        if len(schema) == 1:
            key, definition = next(iter(schema.items()))
            if definition["type"] == "string":
                string_key = key

        generated_text = ""

        for _ in range(128):
            logits = model.get_logits_from_input_ids(params_input_ids)

            if string_key is None:
                # Use the existing generation path for other schemas.
                token_id = max(range(len(logits)), key=lambda i: logits[i])
                params_input_ids.append(token_id)
                params_generated_ids.append(token_id)
                generated_text = model.decode(params_generated_ids)

                if json_object_complete(generated_text):
                    break
                continue

            candidates = sorted(
                range(len(logits)),
                key=lambda i: logits[i],
                reverse=True,
            )

            for token_id in candidates:
                trial_text = model.decode([*params_generated_ids, token_id])
                if trial_text == generated_text:
                    continue

                status = string_object_status(trial_text, string_key)
                if status == "invalid":
                    continue

                params_input_ids.append(token_id)
                params_generated_ids.append(token_id)
                generated_text = trial_text
                break
            else:
                raise RuntimeError("No valid parameter token found")

            if status == "complete":
                break
        else:
            raise RuntimeError("Parameter generation not completed")

        # Stage 3: Parse the completed JSON.
        json_text = generated_text.strip()
        if json_text.startswith("```json\n"):
            json_text = json_text.removeprefix("```json\n")
            json_text = json_text.removesuffix("```").rstrip()
        try:
            gen_params = json.loads(json_text)
        except json.JSONDecodeError as err:
            raise RuntimeError(
                "Generated parameters are invalid JSON"
            ) from err

        if not isinstance(gen_params, dict):
            raise RuntimeError("Parameters must be a JSON object")

        # Stage 4: Validate against the selected function's schema.
        if not validate_arguments(
            gen_params,
            selected_function.parameters,
        ):
            raise RuntimeError(
                f"Invalid arguments for {gen_func}: {gen_params}"
            )

        print("Validated parameters:", gen_params, "\n")

        output_json.add_output(prompt.prompt, gen_func, gen_params)

    return output_json
