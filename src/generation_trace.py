"""Optional records for replaying real constrained argument generation."""

from collections.abc import Callable
from dataclasses import dataclass, field

from .args_json_validator import Function
from .argument_decoder import ArgumentStatus


@dataclass
class CandidateTrial:
    rank: int
    token_id: int
    decoded: str
    status: ArgumentStatus | None
    reason: str


@dataclass
class ArgumentStep:
    before: str
    after: str = ""
    parameter: str | None = None
    candidates: list[CandidateTrial] = field(default_factory=list)


@dataclass
class CallTrace:
    prompt: str
    function: dict[str, object]
    steps: list[ArgumentStep] = field(default_factory=list)
    arguments: dict[str, object] = field(default_factory=dict)

    def start_step(self, prefix: str) -> ArgumentStep:
        step = ArgumentStep(before=prefix)
        self.steps.append(step)
        return step


class RunTrace:
    def __init__(
        self,
        model: str,
        publish: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.model = model
        self.calls: list[CallTrace] = []
        self.publish = publish

    def emit(self, kind: str, **fields: object) -> None:
        if self.publish is not None:
            self.publish({"kind": kind, **fields})

    def start_call(self, prompt: str, function: Function) -> CallTrace:
        call = CallTrace(prompt, function.model_dump(mode="json"))
        self.calls.append(call)
        self.emit("selected", prompt=prompt, function=call.function)
        return call
