
import ast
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
            "-input", str(input_path),
            "-output", str(output_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )

    return result.stdout


def test_function_name_generation(
    generation_output: str,
) -> None:
    assert re.search(
        r"^Selected function: fn_add_numbers$",
        generation_output,
        re.MULTILINE,
    )


def test_parameter_generation(
    generation_output: str,
) -> None:
    match = re.search(
        r"^Raw parameters: (.*)$",
        generation_output,
        re.MULTILINE,
    )

    assert match is not None

    generated_text = ast.literal_eval(match.group(1))
    parameters = json.loads(generated_text)

    assert parameters == {"a": 2, "b": 3}
