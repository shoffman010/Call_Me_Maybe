import argparse
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from .token_validation import TYPE_VALIDATORS


class Prompt(BaseModel):
    """Store one user request from the input JSON file."""

    prompt: str


def val_prompt(json_path: Path) -> list[Prompt]:
    """Read and validate a nonempty list of user prompts from JSON."""
    json_data = json_path.read_bytes()
    valid_prompts: list[Prompt] = TypeAdapter(list[Prompt]).validate_json(
        json_data
    )
    if not valid_prompts:
        raise ValueError("At least one prompt is required")
    for index, prompt in enumerate(valid_prompts, start=1):
        if not prompt.prompt.strip():
            raise ValueError(f"Prompt {index} must not be blank")
    return valid_prompts


class Function(BaseModel):
    """Describe an available function and its parameter and return types."""

    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]


def val_functions(json_path: Path) -> list[Function]:
    """Read function definitions and check their names and parameter types."""
    json_data = json_path.read_bytes()
    valid_functions: list[Function] = (
        TypeAdapter(list[Function]).validate_json(json_data)
    )
    if not valid_functions:
        raise ValueError("At least one function definition is required")

    names: set[str] = set()
    for index, function in enumerate(valid_functions, start=1):
        if not function.name.strip():
            raise ValueError(f"Function {index} must have a non-blank name")
        if "\n" in function.name:
            raise ValueError(
                f"Function {index} name must not contain a newline"
            )
        if function.name in names:
            raise ValueError(f"Duplicate function name: {function.name!r}")
        names.add(function.name)

        for parameter, definition in function.parameters.items():
            parameter_type = definition.get("type")
            field = f"Parameter {parameter!r} of {function.name!r}"
            if parameter_type is None:
                raise ValueError(f"{field} is missing its type")
            if parameter_type not in TYPE_VALIDATORS:
                raise ValueError(
                    f"{field} has unsupported type {parameter_type!r}"
                )

    return valid_functions


def arg_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with default input and output paths."""
    data_dir = Path(__file__).parent.parent / "data"
    parser = argparse.ArgumentParser(
        usage="uv run python -m src --functions_definition "
        "<function_definition_file> --input <input_file> "
        "--output <output_file> [--custom-tokenizer]"
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=data_dir / "input" / "functions_definition.json",
        help="Path to the function definitions JSON file",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=data_dir / "input" / "function_calling_tests.json",
        help="Path to the input prompts JSON file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=data_dir / "output" / "function_calling_results.json",
        help="Path to the generated calls JSON file",
    )
    parser.add_argument(
        "--custom-tokenizer",
        action="store_true",
        help="Use the bonus Python BPE encoder for input prompts",
    )
    return parser
