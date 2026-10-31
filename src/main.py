from pydantic import ValidationError
from llm_sdk import Small_LLM_Model
from .tokenize import encode_input
from .token_validation import json_object_complete
from .args_json_validator import (
    arg_parser,
    val_functions,
    val_prompt,
    Prompt,
    Function
)


def main():
    parser = arg_parser()
    args = parser.parse_args()
    output_path = args.output

    try:
        prompts: list[Prompt] = val_prompt(args.input)
        for i, prompt_ in enumerate(prompts, start=1):
            print(f"prompt {i} = {prompt_.prompt}\n")
    except (ValidationError, OSError, FileNotFoundError) as err:
        parser.error(err)

    try:
        functions: list[Function] = val_functions(args.functions_definition)
        for i, function in enumerate(functions, start=1):
            print(
                f"{functions[0].__class__.__name__} {i} \nname: {function.name}\ndescription: "
                f"{function.description}\nparameter: {function.parameters}\nreturn: {function.returns}\n"
            )
    except (ValidationError, OSError, FileNotFoundError) as err:
        parser.error(err)
    print(output_path)

    model = Small_LLM_Model()
    for prompt in prompts:
        encoded = encode_input(model, functions, prompt)
        input_ids = encoded[0].tolist()
        generated_ids = []

        while True:
            logits = model.get_logits_from_input_ids(input_ids)

            next_token_id = max(
                range(len(logits)),
                key=lambda token: logits[token]
            )

            input_ids.append(next_token_id)
            generated_ids.append(next_token_id)

            generated_text = model.decode(generated_ids)
            if json_object_complete(generated_text):
                break

        print(repr(generated_text))