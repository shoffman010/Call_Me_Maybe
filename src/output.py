

class Output:
    _outputs: list[dict] = []

    def add_output(self, prompt: str, function_name: str, parameters: dict | dict[str, dict]):
        new_dict = {'"prompt":': prompt, '"name":': function_name, '"parameters"': parameters}
        self._outputs.append(new_dict)

    #function to make a json file, appending all outputs to each other