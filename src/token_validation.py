"""Validate completed Python argument values against a function schema."""

from collections.abc import Callable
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
