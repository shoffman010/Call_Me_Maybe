"""Verify the model protocol with mypy and the real SDK."""

import subprocess
import sys
from math import isfinite
from pathlib import Path

import pytest
from llm_sdk import Small_LLM_Model

from src.args_json_validator import Prompt, val_functions
from src.prompt_encoding import (
    ModelSDK,
    encode_input_func,
    encode_input_params,
)


ROOT = Path(__file__).resolve().parents[1]

FAKE_MODELS = """
from src.prompt_encoding import ModelSDK

class Row:
    def tolist(self) -> list[int]:
        return [1]

class Batch:
    def __getitem__(self, key: int, /) -> Row:
        return Row()

class EncodeOnly:
    def encode(self, prompt: str) -> Batch:
        return Batch()

class CompatibleModel(EncodeOnly):
    def decode(self, tokens: list[int]) -> str:
        return "example"

    def get_logits_from_input_ids(self, tokens: list[int]) -> list[float]:
        return [0.0, 1.0]
"""

VALID_USAGE = """
model: ModelSDK = CompatibleModel()
ids: list[int] = model.encode("example")[0].tolist()
text: str = model.decode(ids)
logits: list[float] = model.get_logits_from_input_ids(ids)
"""

INVALID_USAGE = """
incomplete: ModelSDK = EncodeOnly()
model: ModelSDK = CompatibleModel()
model.decode("example")
model.encode(text="example")
"""


@pytest.mark.parametrize(
    ("label", "usage", "expected_errors"),
    [
        ("Compatible model and calls", VALID_USAGE, ()),
        (
            "Incomplete model and incompatible calls",
            INVALID_USAGE,
            (
                'missing following "ModelSDK" protocol members',
                "decode, get_logits_from_input_ids",
                'incompatible type "str"; expected "list[int]"',
                'Unexpected keyword argument "text"',
            ),
        ),
    ],
    ids=["accepted", "rejected"],
)
def test_model_sdk_mypy(
    tmp_path: Path,
    label: str,
    usage: str,
    expected_errors: tuple[str, ...],
) -> None:
    """Compare mypy's results for valid and invalid protocol usage."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--cache-dir",
            str(tmp_path / "mypy-cache"),
            "-c",
            FAKE_MODELS + usage,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    diagnostics = result.stdout + result.stderr
    print(f"\n{label} (mypy exit {result.returncode})")
    print(usage.strip())
    print(diagnostics.strip())

    expected_exit = 1 if expected_errors else 0
    assert result.returncode == expected_exit, diagnostics
    for message in expected_errors:
        assert message in diagnostics


def test_real_sdk_protocol() -> None:
    """Exercise all three prompt paths using the public SDK methods."""
    model: ModelSDK = Small_LLM_Model()
    functions = val_functions(ROOT / "data/input/functions_definition.json")
    by_name = {function.name: function for function in functions}
    math_prompt = Prompt(prompt="What is the sum of 2 and 3?")
    regex_prompt = Prompt(
        prompt="Replace all vowels in 'Programming is fun' with asterisks"
    )
    batches = {
        "function selection": encode_input_func(model, functions, math_prompt),
        "numeric arguments": encode_input_params(
            model, math_prompt, by_name["fn_add_numbers"]
        ),
        "regex arguments": encode_input_params(
            model, regex_prompt, by_name["fn_substitute_string_with_regex"]
        ),
    }

    for label, batch in batches.items():
        ids = batch[0].tolist()
        assert isinstance(ids, list) and ids, label
        assert all(type(token_id) is int for token_id in ids), label
        assert isinstance(model.decode(ids), str), label

        logits = model.get_logits_from_input_ids(ids)
        assert isinstance(logits, list) and logits, label
        assert all(type(x) is float and isfinite(x) for x in logits), label
        assert 0 <= min(ids) <= max(ids) < len(logits), label
        print(
            f"{label}: {len(ids)} token IDs, decoded text, "
            f"{len(logits)} logits"
        )
