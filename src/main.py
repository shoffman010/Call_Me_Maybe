import argparse
from pathlib import Path
from .validation_json import (
    val_functions,
    val_prompt,
    Prompt,
    Function
)
from pydantic import ValidationError

def main():
    parser = argparse.ArgumentParser(
        usage=
        "uv run python -m src –functions_definition "
        "<function_definition_file> –input <input_file> –output <output_file>"
    )
    parser.add_argument(
        "-functions_definition",
        type=Path,
        default=Path(__file__).parent.parent / "data/input/functions_definition.json",
        help="Paste the path of function definition file after -functions_definition flag"
    )
    parser.add_argument(
        "-input",
        type=Path,
        default=Path(__file__).parent.parent / "data/input/function_calling_tests.json",
        help="Paste the path of input file with prompts after -input flag"
    )
    parser.add_argument(
        "-output",
        type=Path,
        required=True,
        help="Path to output file (output/output.json)"
    )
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