from pathlib import Path

import pytest

from src.args_json_validator import Function, val_functions
from src.token_validation import TYPE_VALIDATORS, validate_arguments


ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS_PATH = ROOT / "data/input/functions_definition.json"

# Load the actual function definitions from the project.
FUNCTIONS = val_functions(FUNCTIONS_PATH)

# Representative valid JSON values for every supported type.
VALID_VALUES: dict[str, object] = {
    "string": "example",
    "number": 42.5,
    "integer": 42,
    "boolean": True,
    "null": None,
    "array": [1, "hello", False],
    "object": {"nested": "value"},
}

# Incorrect Python values for each expected JSON type.
INVALID_VALUES: dict[str, object] = {
    "string": 42,
    "number": "42",
    "integer": 3.14,
    "boolean": 1,
    "null": "null",
    "array": {"a": 1},
    "object": [1, 2],
}


def make_valid_arguments(
    function: Function,
) -> dict[str, object]:
    return {
        name: VALID_VALUES[spec["type"]]
        for name, spec in function.parameters.items()
    }


# ---------------------------------------------------------
# 1. Test every function schema loaded from the JSON file
# ---------------------------------------------------------

def test_function_definitions_exist() -> None:
    assert FUNCTIONS


@pytest.mark.parametrize(
    "function",
    FUNCTIONS,
    ids=lambda function: function.name,
)
def test_all_function_schemas_accept_valid_values(
    function: Function,
) -> None:
    arguments = make_valid_arguments(function)

    assert validate_arguments(
        arguments,
        function.parameters,
    )


@pytest.mark.parametrize(
    "function",
    FUNCTIONS,
    ids=lambda function: function.name,
)
def test_all_function_schemas_reject_missing_parameters(
    function: Function,
) -> None:
    arguments = make_valid_arguments(function)

    if not arguments:
        pytest.skip("Function has no parameters")

    missing_key = next(iter(arguments))
    del arguments[missing_key]

    assert not validate_arguments(
        arguments,
        function.parameters,
    )


@pytest.mark.parametrize(
    "function",
    FUNCTIONS,
    ids=lambda function: function.name,
)
def test_all_function_schemas_reject_extra_parameters(
    function: Function,
) -> None:
    arguments = make_valid_arguments(function)

    extra_key = "__unexpected__"
    while extra_key in arguments:
        extra_key += "_"

    arguments[extra_key] = "unexpected"

    assert not validate_arguments(
        arguments,
        function.parameters,
    )


@pytest.mark.parametrize(
    "function, parameter",
    [
        pytest.param(
            function,
            parameter,
            id=f"{function.name}-{parameter}",
        )
        for function in FUNCTIONS
        for parameter in function.parameters
    ],
)
def test_every_parameter_rejects_wrong_type(
    function: Function,
    parameter: str,
) -> None:
    arguments = make_valid_arguments(function)

    expected_type = function.parameters[parameter]["type"]
    arguments[parameter] = INVALID_VALUES[expected_type]

    assert not validate_arguments(
        arguments,
        function.parameters,
    )


# ---------------------------------------------------------
# 2. Test all seven JSON types independently
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "type_name, valid, invalid",
    [
        pytest.param("string", "", 123, id="string-empty"),
        pytest.param("string", "héllo 🐍", None, id="string-unicode"),
        pytest.param("number", 42, True, id="number-integer"),
        pytest.param("number", -2.75, "2.75", id="number-float"),
        pytest.param("integer", -10, 1.5, id="integer-float"),
        pytest.param("integer", 0, False, id="integer-boolean"),
        pytest.param("boolean", False, 0, id="boolean"),
        pytest.param("null", None, "null", id="null"),
        pytest.param("array", [], (), id="array-empty"),
        pytest.param(
            "array",
            [1, "hello", None],
            {"0": 1},
            id="array-mixed",
        ),
        pytest.param("object", {}, [], id="object-empty"),
        pytest.param(
            "object",
            {"nested": [1, 2]},
            [1, 2],
            id="object-nested",
        ),
    ],
)
def test_json_type_validation(
    type_name: str,
    valid: object,
    invalid: object,
) -> None:
    schema = {"value": {"type": type_name}}

    assert validate_arguments({"value": valid}, schema)
    assert not validate_arguments({"value": invalid}, schema)


def test_all_seven_types_are_supported() -> None:
    assert set(TYPE_VALIDATORS) == {
        "string",
        "number",
        "integer",
        "boolean",
        "null",
        "array",
        "object",
    }


# ---------------------------------------------------------
# 3. Test schema and structural edge cases
# ---------------------------------------------------------

def test_empty_schema() -> None:
    assert validate_arguments({}, {})
    assert not validate_arguments({"a": 1}, {})


def test_argument_order_does_not_matter() -> None:
    schema = {
        "a": {"type": "number"},
        "b": {"type": "string"},
    }

    arguments = {
        "b": "hello",
        "a": 42,
    }

    assert validate_arguments(arguments, schema)


def test_unsupported_schema_type_raises_error() -> None:
    schema = {"value": {"type": "unsupported"}}

    with pytest.raises(
        ValueError,
        match="Unsupported type",
    ):
        validate_arguments({"value": 42}, schema)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_numbers_are_rejected(value: float) -> None:
    """Reject non-finite values for a JSON number parameter."""
    assert not validate_arguments({"n": value}, {"n": {"type": "number"}})


def test_large_integer_is_valid_as_a_number() -> None:
    """Validate integers without converting them to floating point."""
    assert validate_arguments({"n": 10**400}, {"n": {"type": "number"}})
