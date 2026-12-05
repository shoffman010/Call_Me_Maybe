"""Check the console summary for repeated and zero-argument functions."""

import pytest

from src.args_json_validator import Function
from src.run_display import RunDisplay


def test_run_display_only_shows_each_schema_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    display = RunDisplay(3, 2)
    greet = Function(
        name="fn_greet",
        description="Greet someone.",
        parameters={"name": {"type": "string"}},
        returns={"type": "string"},
    )
    ping = Function(
        name="fn_ping",
        description="Ping the service.",
        parameters={},
        returns={"type": "null"},
    )

    for index, (prompt, function, args) in enumerate(
        [
            ("Greet Jörg", greet, {"name": "Jörg"}),
            ("Greet John", greet, {"name": "John"}),
            ("Ping the service", ping, {}),
        ],
        start=1,
    ):
        display.prompt(index, prompt)
        display.function(function)
        display.arguments(args)

    output = capsys.readouterr().out
    assert output.count("Required arguments: name (string)") == 1
    assert output.count("Purpose     Greet someone.") == 1
    assert "Constraint  No arguments" in output
    assert 'Arguments:  {"name": "Jörg"}' in output
    assert "[03/03]\n  Prompt:     Ping the service" in output
    assert output.count("Arguments match the schema") == 3


@pytest.mark.parametrize("columns, large", [(100, True), (40, False)])
def test_run_heading_fits_terminal(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    columns: int,
    large: bool,
) -> None:
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setenv("NO_COLOR", "1")
    RunDisplay(1, 1)
    output = capsys.readouterr().out.splitlines()
    if large:
        assert len(output) == 6
        assert all("█" in line for line in output[:5])
        assert all(len(line) <= columns for line in output)
    else:
        assert output[0] == "Call Me Maybe"


def test_runtime_reports_time_below_and_at_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    display = RunDisplay(1, 1)
    display.runtime(24.125)
    display.runtime(900.0)
    output = capsys.readouterr().out
    assert "00:24.125 / 15:00 (under 15 minutes)" in output
    assert "15:00.000 / 15:00 (15-minute mark reached)" in output


def test_terminal_colors_schema_result_and_separates_prompt(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    display = RunDisplay(1, 1)
    display.prompt(1, "First line\nSecond line")
    display.arguments({"a": 2})
    display.schema_result(matches=False)
    output = capsys.readouterr().out
    assert "[01/01]\n  Prompt:     First line" in output
    assert "\n              Second line\n" in output
    assert "\033[32mArguments match the schema\033[0m" in output
    assert "\033[31mNo arguments matching the schema\033[0m" in output


def test_decoding_failure_reports_no_schema_match(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from src.args_json_validator import Prompt
    from src.main import ArgumentGenerationError, generate_outputs

    model = Mock()
    model.decode.side_effect = lambda ids: "fn_ping\n"
    model.get_logits_from_input_ids.return_value = [1.0]
    encoder = Mock()
    encoder.encode.return_value = [-1]
    ping = Function(
        name="fn_ping", description="Ping the service.", parameters={},
        returns={"type": "null"},
    )
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)

    with pytest.raises(ArgumentGenerationError, match="No valid parameter"):
        generate_outputs(model, [Prompt(prompt="Ping")], [ping],
                         prompt_encoder=encoder, display=RunDisplay(1, 1))

    output = capsys.readouterr().out
    assert "\033[31mNo arguments matching the schema\033[0m" in output
    assert "\033[32m" not in output
