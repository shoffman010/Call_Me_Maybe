"""Exercise the benchmark harness without loading Qwen."""

import json
import sys

import numpy as np
import pytest

from scripts import benchmark_thinking_prefill as benchmark
from scripts.benchmark_thinking_prefill import (
    ASSISTANT_TURN,
    CASES,
    PREFILL,
    PrefillEncoder,
    run,
)
from src.args_json_validator import Function, Prompt
from src.main import MAX_ARGUMENT_TOKENS


class CaptureEncoder:
    """Capture the exact text the variant sends to the tokenizer."""

    def __init__(self) -> None:
        self.text = ""

    def encode(self, text: str, /) -> list[int]:
        self.text = text
        return [17]


def test_encoder_changes_only_the_assistant_suffix() -> None:
    prefix = f"user text contains {PREFILL!r}\n{ASSISTANT_TURN}"
    rendered = prefix + PREFILL
    keep, remove = CaptureEncoder(), CaptureEncoder()
    a, b = PrefillEncoder(keep, True), PrefillEncoder(remove, False)

    assert a.encode(rendered) == b.encode(rendered) == [17]
    assert keep.text == rendered
    assert remove.text == prefix
    assert a.prompt_tokens == b.prompt_tokens == 1
    with pytest.raises(ValueError, match="prefill has changed"):
        b.encode(prefix)


class FakeModel:
    """Provide one rejected proposal, then JSON or repeated whitespace."""

    def __init__(self, completion: str) -> None:
        self.completion = completion

    def encode(self, text: str, /) -> np.ndarray:
        return np.array([[25]])

    def decode(self, ids: list[int], /) -> str:
        pieces = ["```", self.completion]
        return "".join(pieces[i] for i in ids)

    def get_logits_from_input_ids(
        self, input_ids: list[int], /,
    ) -> list[float]:
        return [100.0, 10.0]


@pytest.mark.parametrize("stuck", [False, True])
def test_benchmark_records_success_and_token_cap(stuck: bool) -> None:
    case = CASES[1]
    definition = Function(
        name="fn_substitute_string_with_regex",
        description="Replace matching text.",
        parameters={
            key: {"type": "string"}
            for key in ("source_string", "regex", "replacement")
        },
        returns={"type": "string"},
    )
    completion = json.dumps({
        "source_string": case.source,
        "regex": "[aeiou]",
        "replacement": case.replacement,
    })
    model = FakeModel(" " if stuck else completion)

    result = run(model, definition, Prompt(prompt=case.prompt), case, True)
    calls = MAX_ARGUMENT_TOKENS if stuck else 1
    assert result.calls == result.rejected == calls
    assert result.first is not None and result.first.rank == 1
    assert result.first_accepted is not None
    assert result.first_accepted.rank == 2
    assert result.success.correct is not stuck
    if stuck:
        assert result.error == "Parameter generation not completed"
        assert result.success.actual is None
    else:
        assert result.error is None
        assert result.success.actual == case.expected_text


@pytest.mark.parametrize(
    ("args", "headings", "repeats"),
    [
        (
            [],
            ["Prompt 1/3: numbers", "Prompt 2/3: vowels", "Prompt 3/3: cat"],
            [],
        ),
        (
            ["--prompt", "vowels", "--repeats", "3"],
            ["Prompt 1/1: vowels"],
            ["Repeat 1/3", "Repeat 2/3", "Repeat 3/3"],
        ),
    ],
)
def test_main_labels_prompt_and_repeat_separately(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    args: list[str], headings: list[str], repeats: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_thinking_prefill.py", *args])
    monkeypatch.setattr(benchmark, "Small_LLM_Model", lambda **_: object())
    result = benchmark.Result(
        10, 1, 0, None, None, 1.0, 0.5,
        benchmark.Success(True, "expected"), None,
    )
    monkeypatch.setattr(benchmark, "run", lambda *_: result)

    benchmark.main()

    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert [line for line in lines if line.startswith("Prompt ")] == headings
    assert [line for line in lines if line.startswith("Repeat ")] == repeats
    arms = [line for line in lines if line.endswith(" prefill:")]
    runs = len(headings) * max(1, len(repeats))
    assert len(arms) == 2 * runs
    for index in range(0, len(arms), 2):
        assert set(arms[index:index + 2]) == {
            "with prefill:", "without prefill:",
        }


class FakeGreedyModel(FakeModel):
    """Supply top-scoring IDs and capture complete input histories."""

    def __init__(self, planned: list[int]) -> None:
        super().__init__("")
        self.planned = iter(planned)
        self.histories: list[list[int]] = []

    def encode(self, text: str, /) -> np.ndarray:
        # Simulate the prompt already containing one of the model's EOS IDs.
        return np.array([[151645, 17]])

    def decode(self, ids: list[int], /) -> str:
        # Isolated bytes are not a substitute for joint decoding.
        text = "".join({2: "�", 3: "�", 4: "}", 5: "tail",
                        151668: "</think>"}.get(i, "") for i in ids)
        return text.replace("��", "é")

    def get_logits_from_input_ids(
        self, input_ids: list[int], /,
    ) -> list[float]:
        self.histories.append(input_ids.copy())
        logits = [0.0] * 151669
        logits[next(self.planned)] = 100.0
        return logits


@pytest.mark.parametrize(
    ("planned", "cap", "eos", "expected"),
    [
        ([151643], 2, 151643, ""),
        ([2, 3, 151668, 4, 5, 151645], 8, 151645, "é</think>}tail"),
        ([2, 3], 2, None, "é"),
    ],
)
def test_raw_generation_stops_only_on_new_eos_or_cap(
    capsys: pytest.CaptureFixture[str],
    planned: list[int], cap: int, eos: int | None, expected: str,
) -> None:
    function = Function(
        name="fn_substitute_string_with_regex",
        description="Replace matching text.",
        parameters={
            key: {"type": "string"}
            for key in ("source_string", "regex", "replacement")
        },
        returns={"type": "string"},
    )
    model = FakeGreedyModel(planned)
    row = benchmark.run_raw(
        model, function, Prompt(prompt=CASES[1].prompt), False, cap,
    )
    assert row.prompt_tokens == 2
    assert row.generated_ids == planned
    assert row.text == expected
    assert row.eos == eos
    assert model.histories == [
        [151645, 17, *planned[:step]] for step in range(len(planned))
    ]
    benchmark.print_raw(row, cap)
    output = capsys.readouterr().out
    assert f"generated tokens {len(planned)}" in output
    assert "rejected" not in output
    if eos is not None:
        assert f"stop: EOS {benchmark.EOS[eos]} (ID {eos})" in output
    else:
        assert f"stop: token cap ({cap}); EOS not reached" in output
    assert f"\n{expected}\n    --- end continuation ---" in output
