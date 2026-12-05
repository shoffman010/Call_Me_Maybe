"""Verify the debugger reports actual choices from one set of logits."""

from io import StringIO
from unittest.mock import Mock

from scripts.debug_token_trace import TokenTrace
from src.args_json_validator import Function, Prompt
from src.main import _generate_arguments


def test_trace_reports_ranked_rejections_and_accepted_prefix() -> None:
    tokens = ["", '{"enabled":', '"false"', "false}", "true}"]
    tokens += ['"wrong"'] * 5
    model = Mock()
    model.decode.side_effect = lambda ids: "".join(tokens[i] for i in ids)
    model.get_logits_from_input_ids.side_effect = [
        [0, 9, 0, 0, 0, 0, 0, 0, 0, 0],
        [9, 0, 8, 2, 1, 7, 6, 5, 4, 3],
    ]
    encoder = Mock()
    encoder.encode.return_value = [-1]
    function = Function(
        name="fn_set_wifi",
        description="Set Wi-Fi state.",
        parameters={"enabled": {"type": "boolean"}},
        returns={"type": "null"},
    )
    trace = TokenTrace()
    trace.stdin = StringIO("c\ncandidates\nc\n")
    trace.stdout = StringIO()
    trace.use_rawinput = False

    result = trace.runcall(
        _generate_arguments, model, encoder, Prompt(prompt="Turn Wi-Fi off."),
        function,
    )

    output = trace.stdout.getvalue()
    assert result == {"enabled": False}
    compact, details = output.split("Step 02")
    table, replay = details.split("New prefix:")
    assert "Step 01 | token 1" in compact
    assert "Logit rank" not in compact
    assert 'Prefix: {"enabled":' in table
    assert "Schema: enabled: boolean (required)" in table
    assert all(header in table for header in (
        "Logit rank", "Token ID", "Decoded", "Status", "Decision",
    ))
    lines = [line.split(maxsplit=2) for line in table.splitlines()
             if line and line[0].isdigit()]
    assert [(rank, token) for rank, token, _ in lines] == [
        ("1", "0"), ("2", "2"), ("3", "5"), ("4", "6"),
        ("5", "7"), ("6", "8"), ("7", "9"), ("8", "3"),
    ]
    assert "not checked" in lines[0][2]
    assert "SKIP: decoded text unchanged" in lines[0][2]
    assert "REJECT: 'enabled': expected boolean, got string" in lines[1][2]
    assert all("invalid" in line[2] and "REJECT:" in line[2]
               for line in lines[1:-1])
    assert "complete" in lines[-1][2].split()
    assert lines[-1][2].endswith("ACCEPT: complete")
    assert replay.startswith(' {"enabled":false}')
    assert "Logit rank" in replay
    assert "not checked" in replay
    assert model.get_logits_from_input_ids.call_count == 2
