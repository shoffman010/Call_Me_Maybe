from collections.abc import Mapping


class Output:
    _outputs: list[dict[str, object]] = []

    def add_output(
        self,
        prompt: str,
        function_name: str,
        parameters: Mapping[str, object],
    ) -> None:
        new_dict: dict[str, object] = {
            '"prompt":': prompt,
            '"name":': function_name,
            '"parameters"': parameters,
        }
        self._outputs.append(new_dict)

    # Function to make a JSON file, appending all outputs to each other.
