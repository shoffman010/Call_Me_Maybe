import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def generation_output(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    test_dir = tmp_path_factory.mktemp("generation")
    input_path = test_dir / "prompts.json"
    output_path = test_dir / "output.json"

    input_path.write_text(
        json.dumps([
            {"prompt": "What is the sum of 2 and 3?"}
        ]),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m", "src",
            "--input", str(input_path),
            "--output", str(output_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )

    calls = json.loads(output_path.read_text(encoding="utf-8"))
    assert calls == [{
        "prompt": "What is the sum of 2 and 3?",
        "name": "fn_add_numbers",
        "parameters": {"a": 2, "b": 3},
    }]
    return result.stdout


def test_function_name_generation(
    generation_output: str,
) -> None:
    assert re.search(
        r"^  Function:   fn_add_numbers$",
        generation_output,
        re.MULTILINE,
    )


def test_parameter_generation(
    generation_output: str,
) -> None:
    match = re.search(
        r"^  Arguments:  (.*)$",
        generation_output,
        re.MULTILINE,
    )

    assert match is not None

    parameters = json.loads(match.group(1))

    assert parameters == {"a": 2, "b": 3}


def test_run_showcase(generation_output: str) -> None:
    assert generation_output.splitlines()[0] == "Call Me Maybe"
    assert "[01/01]\n  Prompt:     " in generation_output
    assert "What is the sum of 2 and 3?" in generation_output
    assert "Required arguments: a (number), b (number)" in generation_output
    assert "Arguments match the schema" in generation_output
    assert "1 generated call saved to" in generation_output
    assert "Calls were generated, not executed." in generation_output
    assert "/ 15:00 (under 15 minutes)" in generation_output
