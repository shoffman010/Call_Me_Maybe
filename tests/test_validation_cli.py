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
        "--output", str(tmp_path / "output.json")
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
        "--input", str(input_path),
        "--functions_definition", str(function_path),
        "--output", str(output_path),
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

    result = run_cli(
        "--input", str(missing_path),
        "--output", str(tmp_path / "output.json"),
    )

    assert result.returncode != 0
    assert str(missing_path) in result.stderr


@pytest.mark.parametrize(
    "validator",
    [val_prompt, val_functions],
)
def test_invalid_json_syntax(validator, tmp_path: Path) -> None:
    """Malformed JSON should produce a Pydantic validation error."""
    json_path = tmp_path / "invalid.json"
    json_path.write_text(
        '[{"prompt": "Unclosed string}',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError) as exc_info:
        validator(json_path)

    assert exc_info.value.errors()[0]["type"] == "json_invalid"


@pytest.mark.parametrize(
    "validator",
    [val_prompt, val_functions],
)
def test_wrong_json_structure(validator, tmp_path: Path) -> None:
    """Validators must reject an object instead of an array."""
    json_path = tmp_path / "wrong_structure.json"
    json_path.write_text(
        '{"unexpected": "object"}',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError) as exc_info:
        validator(json_path)

    assert exc_info.value.errors()[0]["type"] == "list_type"


def test_output_argument_defaults_to_project_output() -> None:
    """Use the default output path when --output is omitted."""
    args = arg_parser().parse_args([])

    assert args.output == (
        ROOT / "data" / "output" / "function_calling_results.json"
    )


def function_data(
    name: str = "fn_test",
    parameter: dict[str, str] | None = None,
) -> dict[str, object]:
    """Build a minimal function definition for input validation."""
    return {
        "name": name,
        "description": "Test function",
        "parameters": {} if parameter is None else {"value": parameter},
        "returns": {"type": "string"},
    }


@pytest.mark.parametrize(
    ("target", "payload", "message"),
    [
        ("--input", b"", "Invalid JSON"),
        ("--input", b" \n", "Invalid JSON"),
        ("--input", b"\xff", "Invalid JSON"),
        ("--input", b"[]", "At least one prompt"),
        ("--input", b'[{"prompt": ""}]', "Prompt 1 must not be blank"),
        ("--input", b'[{"prompt": "   "}]', "Prompt 1 must not be blank"),
        ("--functions_definition", b"", "Invalid JSON"),
        ("--functions_definition", b"[]", "At least one function definition"),
        (
            "--functions_definition",
            json.dumps([function_data(name=" ")]).encode(),
            "Function 1 must have a non-blank name",
        ),
        (
            "--functions_definition",
            json.dumps([function_data(), function_data()]).encode(),
            "Duplicate function name",
        ),
        (
            "--functions_definition",
            json.dumps([function_data(parameter={})]).encode(),
            "is missing its type",
        ),
        (
            "--functions_definition",
            json.dumps(
                [function_data(parameter={"type": "unknown"})]
            ).encode(),
            "has unsupported type",
        ),
    ],
)
def test_invalid_input_fails_before_model_load(
    target: str,
    payload: bytes,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject invalid input with a filename and no model initialization."""
    import src.main as app

    def fail_if_loaded() -> None:
        pytest.fail("The model was initialized before validating the input")

    path = tmp_path / "invalid.json"
    path.write_bytes(payload)
    monkeypatch.setattr(app, "Small_LLM_Model", fail_if_loaded)
    monkeypatch.setattr(
        sys, "argv",
        ["src", target, str(path), "--output", str(tmp_path / "out.json")],
    )

    with pytest.raises(SystemExit) as exc_info:
        app.main()

    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert str(path) in stderr
    assert message in stderr


def test_empty_value_requests_and_zero_arg_functions(tmp_path: Path) -> None:
    """Allow meaningful prompts and a function with no parameters."""
    prompts = tmp_path / "prompts.json"
    functions = tmp_path / "functions.json"
    prompts.write_text(json.dumps([{"prompt": "Echo the empty string"}]))
    functions.write_text(json.dumps([function_data()]))

    assert val_prompt(prompts)[0].prompt == "Echo the empty string"
    assert val_functions(functions)[0].parameters == {}


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("model", "Could not load the model: SDK unavailable"),
        ("generation", "Could not generate function calls: No valid token"),
        ("output", "Could not write output"),
    ],
)
def test_runtime_errors_have_cli_diagnostics(
    stage: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exit cleanly on model, generation, and output failures."""
    from unittest.mock import Mock

    import src.main as app
    from src.output import Output

    output_path = tmp_path / "output.json"
    if stage == "output":
        output_path.mkdir()

    model = Mock()
    model_factory = Mock(return_value=model)
    if stage == "model":
        model_factory.side_effect = RuntimeError("SDK unavailable")
    elif stage == "generation":
        model.encode.side_effect = RuntimeError("No valid token")
    else:
        monkeypatch.setattr(
            app, "generate_outputs", Mock(return_value=Output())
        )

    monkeypatch.setattr(app, "Small_LLM_Model", model_factory)
    monkeypatch.setattr(sys, "argv", ["src", "--output", str(output_path)])

    with pytest.raises(SystemExit) as exc_info:
        app.main()

    assert exc_info.value.code == 1
    stderr = capsys.readouterr().err
    assert message in stderr
    if stage == "output":
        assert str(output_path) in stderr
    else:
        assert not output_path.exists()


def test_non_finite_output_cannot_replace_existing_file(
    tmp_path: Path,
) -> None:
    """Reject non-finite nested values before opening the destination."""
    from src.output import Output

    path = tmp_path / "output.json"
    path.write_text("[]\n", encoding="utf-8")
    output = Output()
    output.add_output("Test", "fn_test", {"values": [float("nan")]})

    with pytest.raises(ValueError, match="Out of range float"):
        output.make_json_file(path)

    assert path.read_text(encoding="utf-8") == "[]\n"
