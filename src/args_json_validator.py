import argparse
from pathlib import Path

from pydantic import BaseModel, TypeAdapter


class Prompt(BaseModel):
    prompt: str


def val_prompt(json_path: Path) -> list[Prompt]:
    json_string = json_path.read_text(encoding="utf-8")
    valid_prompts: list[Prompt] = TypeAdapter(list[Prompt]).validate_json(
        json_string
    )
    return valid_prompts


class Function(BaseModel):
    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]


def val_functions(json_path: Path) -> list[Function]:
    json_string = json_path.read_text(encoding="utf-8")
    valid_functions: list[Function] = (
        TypeAdapter(list[Function]).validate_json(json_string)
    )
    return valid_functions


def arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        usage="uv run python -m src --functions_definition "
        "<function_definition_file> --input <input_file> --output <output_file>"
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data/input/functions_definition.json"
        ),
        help="Paste the path of function definition "
             "file after --functions_definition flag",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data/input/function_calling_tests.json"
        ),
        help="Paste the path of input file with prompts after --input flag",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to output file (output/output.json)",
    )

    return parser
