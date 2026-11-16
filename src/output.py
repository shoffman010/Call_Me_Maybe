import json
from collections.abc import Mapping
from pathlib import Path


class Output:
    def __init__(self) -> None:
        self._outputs: list[dict[str, object]] = []

    def add_output(
        self,
        prompt: str,
        function_name: str,
        parameters: Mapping[str, object],
    ) -> None:
        result: dict[str, object] = {
            "prompt": prompt,
            "name": function_name,
            "parameters": dict(parameters),
        }
        self._outputs.append(result)

    def make_json_file(self, output_path: Path) -> None:
        """Serialize strict JSON and write it to the requested path."""
        content = json.dumps(
            self._outputs, indent=2, ensure_ascii=False, allow_nan=False
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content + "\n", encoding="utf-8")
