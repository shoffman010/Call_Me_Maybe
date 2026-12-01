import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from llm_sdk import Small_LLM_Model
from src.args_json_validator import Function, Prompt
from src.main import generate_outputs


@pytest.mark.parametrize(
    ("stop_score", "continue_score", "expected_name"),
    [
        pytest.param(10.0, 5.0, "fn_find", id="stop-at-shared-prefix"),
        pytest.param(5.0, 10.0, "fn_find_all", id="continue-to-longer-name"),
    ],
)
def test_function_name_can_stop_or_continue_at_shared_prefix(
    tmp_path: Path,
    stop_score: float,
    continue_score: float,
    expected_name: str,
) -> None:
    """Reject an early newline and rank legal choices at the shared name."""
    tokens = ["fn_fi", "nd", "\n", "_all\n", "{}"]
    prefix, end_of_find, newline, all_and_newline, empty_object = range(
        len(tokens)
    )
    name_prompt_id, argument_prompt_id = -1, -2
    logits = {
        (name_prompt_id,): {prefix: 10.0},
        (name_prompt_id, prefix): {newline: 10.0, end_of_find: 5.0},
        (name_prompt_id, prefix, end_of_find): {
            newline: stop_score,
            all_and_newline: continue_score,
        },
        (argument_prompt_id,): {empty_object: 10.0},
    }

    def get_logits(input_ids: list[int]) -> list[float]:
        scores = logits[tuple(input_ids)]
        return [
            scores.get(token_id, float("-inf"))
            for token_id in range(len(tokens))
        ]

    model = Mock(spec=Small_LLM_Model)
    model.encode.side_effect = [
        np.array([[name_prompt_id]]),
        np.array([[argument_prompt_id]]),
    ]
    model.decode.side_effect = lambda ids: "".join(tokens[i] for i in ids)
    model.get_logits_from_input_ids.side_effect = get_logits
    functions = [
        Function(
            name=name,
            description=name,
            parameters={},
            returns={"type": "string"},
        )
        for name in ("fn_find", "fn_find_all")
    ]
    prompt = Prompt(prompt="Find the matching items")

    output = generate_outputs(model, [prompt], functions)
    output_path = tmp_path / "output.json"
    output.make_json_file(output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == [
        {"prompt": prompt.prompt, "name": expected_name, "parameters": {}}
    ]
