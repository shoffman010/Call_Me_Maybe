
import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.args_json_validator import arg_parser, val_functions, val_prompt


ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "input"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the application as a separate Python process."""
    return subprocess.run(
        [sys.executable, "-m", "src", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_default_json_files(tmp_path: Path) -> None:
    """Default input files should be read and validated."""
    prompts = val_prompt(INPUT_DIR / "function_calling_tests.json")
    functions = val_functions(INPUT_DIR / "functions_definition.json")

    assert len(prompts) > 0
    assert len(functions) > 0
    assert prompts[0].prompt == "What is the sum of 2 and 3?"
    assert functions[0].name == "fn_add_numbers"

    result = run_cli(
        "-output", str(tmp_path / "output.json")
    )

    assert result.returncode == 0, result.stderr
    assert "What is the sum of 2 and 3?" in result.stdout
    assert "fn_add_numbers" in result.stdout


def test_custom_json_paths(tmp_path: Path) -> None:
    """CLI should use supplied files instead of defaults."""
    input_path = tmp_path / "custom_prompts.json"
    function_path = tmp_path / "custom_functions.json"

    input_path.write_text(
        json.dumps([{"prompt": "CUSTOM_TEST_PROMPT"}]),
        encoding="utf-8",
    )

    function_path.write_text(
        json.dumps([
            {
                "name": "custom_test_function",
                "description": "Test function",
                "parameters": {
                    "value": {"type": "number"}
                },
                "returns": {"type": "number"},
            }
        ]),
        encoding="utf-8",
    )

    # Verify custom CLI paths without depending on model inference.
    output_path = tmp_path / "output.json"
    args = arg_parser().parse_args([
        "-input", str(input_path),
        "-functions_definition", str(function_path),
        "-output", str(output_path),
    ])

    assert args.input == input_path
    assert args.functions_definition == function_path
    assert args.output == output_path

    prompts = val_prompt(args.input)
    functions = val_functions(args.functions_definition)

    assert len(prompts) == 1
    assert prompts[0].prompt == "CUSTOM_TEST_PROMPT"
    assert len(functions) == 1
    assert functions[0].name == "custom_test_function"
    assert functions[0].parameters == {"value": {"type": "number"}}


def test_missing_input_file(tmp_path: Path) -> None:
    """Missing input files must result in a failed process."""
    missing_path = tmp_path / "missing.json"
