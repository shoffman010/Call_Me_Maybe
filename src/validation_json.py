from pydantic import BaseModel, ValidationError, TypeAdapter
from pathlib import Path

class Prompt(BaseModel):
    prompt: str

def val_prompt() -> list[Prompt]:
    json_path = Path(__file__).parent.parent / "data/input/function_calling_tests.json"
    json_string = json_path.read_text(encoding="utf-8")
    valid_prompts: list[Prompt] = TypeAdapter(list[Prompt]).validate_json(json_string)
    return valid_prompts

class Functions(BaseModel):
    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]

def val_functions() -> list[Functions]:
    json_path = Path(__file__).parent.parent /"data/input/functions_definition.json"
    json_string = json_path.read_text(encoding="utf-8")
    valid_functions: list[Functions] = TypeAdapter(list[Functions]).validate_json(json_string)
    return valid_functions
if __name__ == "__main__":
    try:
        prompts: list[Prompt] = val_prompt()
        for i, prompt in enumerate(prompts, start=1):
            print(f"prompt {i} = {prompt.prompt}\n")
    except ValidationError as err:
        print(err)

    try:
        functions: list[Functions] = val_functions()
        for i, _ in enumerate(functions, start=1):
            print(
                f"{functions[0].__class__.__name__} {i} \nname: {_.name}\ndescription: "
                f"{_.description}\nparameter: {_.parameters}\nreturn: {_.returns}\n"
            )
    except ValidationError as err:
        print(err)