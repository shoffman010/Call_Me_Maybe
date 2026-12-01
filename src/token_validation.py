from collections.abc import Callable
from enum import Enum, auto
import json
import math


TYPE_VALIDATORS: dict[str, Callable[[object], bool]] = {
    "string": lambda value: isinstance(value, str),
    "number": lambda value: type(value) is int
    or (type(value) is float and math.isfinite(value)),
    "integer": lambda value: type(value) is int,
    "boolean": lambda value: type(value) is bool,
    "null": lambda value: value is None,
    "array": lambda value: isinstance(value, list),
    "object": lambda value: isinstance(value, dict),
}


class StringState(Enum):
    """Name the states for consuming a JSON string one character at a time."""

    EXPECT_QUOTE = auto()
    IN_STRING = auto()
    AFTER_BACKSLASH = auto()
    COMPLETE = auto()


SIMPLE_ESCAPES = {'"', "\\", "/", "b", "f", "n", "r", "t"}


def advance_string(state: StringState, token: str) -> StringState | None:
    """Consume one character and return the next state, or None to reject."""
    if state is StringState.EXPECT_QUOTE:
        if token == '"':
            return StringState.IN_STRING
        return None

    if state is StringState.IN_STRING:
        if token == '"':
            return StringState.COMPLETE
        if token == "\\":
            return StringState.AFTER_BACKSLASH
        if ord(token) >= 32:
            return StringState.IN_STRING
        return None

    if state is StringState.AFTER_BACKSLASH:
        if token in SIMPLE_ESCAPES:
            return StringState.IN_STRING

    return None


def string_object_status(text: str, key: str) -> str:
    """Check a compact JSON object with one string parameter."""
    prefix = "{" + json.dumps(key) + ":"

    if prefix.startswith(text):
        return "incomplete"

    if not text.startswith(prefix):
        return "invalid"

    value_start = len(prefix)
    while value_start < len(text) and text[value_start] in " \t\r\n":
        value_start += 1

    state = StringState.EXPECT_QUOTE

    for index in range(value_start, len(text)):
        next_state = advance_string(state, text[index])
        if next_state is None:
            return "invalid"

        state = next_state
        if state is StringState.COMPLETE:
            suffix = text[index + 1:]
            if suffix == "}":
                return "complete"
            if suffix == "":
                return "incomplete"
            return "invalid"

    return "incomplete"


def json_object_complete(text: str) -> bool:
    """Detect a closed top-level object while ignoring braces in strings."""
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
    """Check that the argument names and values match the function schema."""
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
