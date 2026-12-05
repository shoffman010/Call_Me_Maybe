"""Verify recorded frames come from the constrained decoder."""

from unittest.mock import Mock

from src.args_json_validator import Function, Prompt
from src.generation_trace import RunTrace
from src.main import generate_outputs


def test_trace_records_the_actual_candidate_order() -> None:
    tokens = [
        "fn_label\n",
        '{"count":',
        '"five"',
        '5,"surprise":',
        "5}",
        "6}",
    ]
    model = Mock()
    model.decode.side_effect = lambda ids: "".join(tokens[i] for i in ids)
    model.get_logits_from_input_ids.side_effect = [
        [5, 0, 0, 0, 0, 0],
        [0, 5, 0, 0, 0, 0],
        [0, 0, 5, 4, 3, 2],
    ]
    encoder = Mock()
    encoder.encode.side_effect = [[-1], [-2]]
    prompt = Prompt(prompt="Label five items.")
    function = Function(
        name="fn_label",
        description="Label a count of items.",
        parameters={"count": {"type": "integer"}},
        returns={"type": "null"},
    )
    events: list[dict[str, object]] = []
    trace = RunTrace(model="test", publish=events.append)

    output = generate_outputs(
        model, [prompt], [function], prompt_encoder=encoder, trace=trace
    )
    call = trace.calls[0]
    assert call.arguments == output.calls[0].parameters == {"count": 5}
    assert call.function == function.model_dump()
    first, second = call.steps
    assert first.parameter == "count"
    assert first.after == second.before == '{"count":'
    assert second.after == '{"count":5}'
    assert [trial.rank for trial in second.candidates] == [1, 2, 3]
    assert [trial.token_id for trial in second.candidates] == [2, 3, 4]
    assert [trial.status for trial in second.candidates] == [
        "invalid", "invalid", "complete"
    ]
    assert [trial.decoded for trial in second.candidates] == [
        '"five"', '5,"surprise":', "5}"
    ]
    assert "expected integer" in second.candidates[0].reason
    assert model.get_logits_from_input_ids.call_count == 3
    assert [event["kind"] for event in events] == [
        "prompt", "inference", "logits", "selected",
        "inference", "logits", "step", "inference", "logits", "step",
        "result",
    ]
    assert [event["stage"] for event in events
            if event["kind"] == "inference"] == [
        "Function name", "Arguments", "Arguments",
    ]
