"""Verify schema rules at token boundaries and inside candidate tokens."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from llm_sdk import Small_LLM_Model
from src.argument_decoder import ArgumentDecoder
from src.args_json_validator import Function, Prompt
from src.main import generate_outputs


@pytest.mark.parametrize("use_custom", [False, True])
def test_invalid_tokens_are_skipped_before_generation(
    tmp_path: Path, use_custom: bool,
) -> None:
    """Reject wrong types, keys, and suffixes without committing their IDs."""
    tokens = [
        "fn_label\n",
        '{"count":',
        '"five"',
        '5,"surprise":',
        '5,"label":!',
        '5,"label":"',
        'ok"}garbage',
        'ok"}',
    ]
    name_prefix, argument_prefix = -1, -2
    ranks = {
        (name_prefix,): [0],
        (argument_prefix,): [1],
        (argument_prefix, 1): [2, 3, 4, 5],
        (argument_prefix, 1, 5): [6, 7],
    }

    def get_logits(input_ids: list[int]) -> list[float]:
        scores = [float("-inf")] * len(tokens)
        for score, token_id in enumerate(reversed(ranks[tuple(input_ids)])):
            scores[token_id] = float(score)
        return scores

    model = Mock(spec=Small_LLM_Model)
    model.encode.side_effect = [
        np.array([[name_prefix]]),
        np.array([[argument_prefix]]),
    ]
    model.decode.side_effect = lambda ids: "".join(tokens[i] for i in ids)
    model.get_logits_from_input_ids.side_effect = get_logits

    prompt = Prompt(prompt="Label five items as ok.")
    function = Function(
        name="fn_label",
        description="Label a count of items.",
        parameters={"count": {"type": "integer"}, "label": {"type": "string"}},
        returns={"type": "null"},
    )
    custom = Mock() if use_custom else None
    if custom is not None:
        custom.encode.side_effect = [[name_prefix], [argument_prefix]]
        model.encode.side_effect = AssertionError("Unexpected SDK encode")
    output = generate_outputs(
        model, [prompt], [function], prompt_encoder=custom
    )
    if custom is not None:
        assert custom.encode.call_count == 2
        model.encode.assert_not_called()
    output_path = tmp_path / "output.json"
    output.make_json_file(output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == [
        {
            "prompt": prompt.prompt,
            "name": function.name,
            "parameters": {"count": 5, "label": "ok"},
        }
    ]


@pytest.mark.parametrize(
    ("type_name", "json_value"),
    [
        ("string", r'"caf\u00E9\u00e9a"'),
        ("integer", "-42"),
        ("number", "-2.25e+1"),
        ("boolean", "false"),
        ("null", "null"),
        ("array", '[1,{"nested":[true,null]}]'),
        ("object", '{"nested":[1,"hello",{}]}'),
    ],
)
def test_all_supported_types_accept_every_prefix(
    type_name: str,
    json_value: str,
) -> None:
    """Accept each character prefix leading to a valid argument object."""
    decoder = ArgumentDecoder({"value": {"type": type_name}})
    text = '{"value":' + json_value + "}"
    assert all(
        decoder.status(text[:end]) == "incomplete"
        for end in range(len(text))
    )
    assert decoder.status(text) == "complete"


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        '{"count":01',
        '{"count":1.0',
        '{"count":1e2',
        '{"count":1,"count":',
        '{"count":1,}',
        '{"count":1,"name":"x",',
        r'{"count":1,"name":"\u00xz',
        r'{"count":1,"name":"\u00e"}',
        '{"count":1,"name":"x"} {}',
    ],
)
def test_rejects_schema_and_json_violations(text: str) -> None:
    """Reject invalid prefixes as soon as the error is visible."""
    decoder = ArgumentDecoder({
        "count": {"type": "integer"},
        "name": {"type": "string"},
    })
    assert decoder.status(text) == "invalid"


def test_argument_order_and_whitespace() -> None:
    """Permit equivalent JSON layouts and zero-argument functions."""
    decoder = ArgumentDecoder({
        "first": {"type": "string"},
        "second": {"type": "number"},
    })
    assert decoder.status(' \n{ "second": 2, "first": "ok" }\r') == "complete"
    assert ArgumentDecoder({}).status("{ }") == "complete"
    assert decoder.status('{"second":1e400') == "invalid"


def test_rejection_reasons_come_from_schema() -> None:
    decoder = ArgumentDecoder(
        {"a": {"type": "number"}, "b": {"type": "number"}}
    )
    assert decoder.check('{"a":5}') == (
        "invalid", "missing required keys: b"
    )
    assert decoder.check('{"a":"5"') == (
        "invalid", "'a': expected number, got string"
    )
