from collections.abc import Callable

TYPE_VALIDATORS: dict[str, Callable[[object], bool]] = {
    "string": lambda value: isinstance(value, str),
    "number": lambda value: type(value) in (int, float),
    "integer": lambda value: type(value) is int,
    "boolean": lambda value: type(value) is bool,
    "null": lambda value: value is None,
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
}


def json_object_complete(text: str) -> bool:
    depth = 0
    started = False
    in_string = False
    escaped = False

    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
            started = True
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False

            if started and depth == 0:
                return True

    return False


def validate_arguments(
    arguments: dict[str, object],
    schema: dict[str, dict[str, str]],
) -> bool:
    if arguments.keys() != schema.keys():
        return False

    for name, value in arguments.items():
        expected_type = schema[name]["type"]

        validator = TYPE_VALIDATORS.get(expected_type)

        if validator is None:
            raise ValueError(f"Unsupported type: {expected_type}")

        if not validator(value):
            return False

    return True
