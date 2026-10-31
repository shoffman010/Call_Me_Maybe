from pydantic import BaseModel, TypeAdapter
from pathlib import Path

class Prompt(BaseModel):
    prompt: str

def val_prompt(json_path: Path) -> list[Prompt]:
    json_string = json_path.read_text(encoding="utf-8")
    valid_prompts: list[Prompt] = TypeAdapter(list[Prompt]).validate_json(json_string)
    return valid_prompts

class Function(BaseModel):
    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    returns: dict[str, str]

def val_functions(json_path: Path) -> list[Function]:
    json_string = json_path.read_text(encoding="utf-8")
    valid_functions: list[Function] = TypeAdapter(list[Function]).validate_json(json_string)
    return valid_functions