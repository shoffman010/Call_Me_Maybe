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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(self._outputs, file, indent=2, ensure_ascii=False)
            file.write("\n")
