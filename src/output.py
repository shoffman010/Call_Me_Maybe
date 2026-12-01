import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, Field


class FunctionCall(BaseModel):
    """Store the prompt, selected function name, and generated arguments."""

    prompt: str
    name: str
    parameters: dict[str, object]


class Output(BaseModel):
    """Collect function calls for serialization as a JSON array."""

    calls: list[FunctionCall] = Field(default_factory=list)

    def add_output(
        self,
        prompt: str,
        function_name: str,
        parameters: Mapping[str, object],
    ) -> None:
        """Validate and append the function call for one user prompt."""
        self.calls.append(
            FunctionCall(
                prompt=prompt,
                name=function_name,
                parameters=dict(parameters),
            )
        )

    def make_json_file(self, output_path: Path) -> None:
        """Serialize strict JSON and write it to the requested path."""
        content = json.dumps(
            [call.model_dump() for call in self.calls],
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content + "\n", encoding="utf-8")
