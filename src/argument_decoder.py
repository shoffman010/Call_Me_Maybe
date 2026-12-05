"""Recognize complete argument objects and prefixes that can reach them."""

from dataclasses import dataclass
from enum import Enum, auto
import json
import math
from typing import Literal


ArgumentStatus = Literal["incomplete", "invalid", "complete"]
JSON_WHITESPACE = " \t\r\n"
DIGITS = "0123456789"
VALUE_TYPES = {
    '"': "string",
    "t": "boolean",
    "f": "boolean",
    "n": "null",
    "[": "array",
    "{": "object",
}


class ArgumentDecoder:
    """Check speculative argument text against one selected function schema."""

    def __init__(self, schema: dict[str, dict[str, str]]) -> None:
        """Prepare literal key spellings once for this schema."""
        self.schema = schema
        self.key_spellings = {
            json.dumps(name, ensure_ascii=ascii_only): name
            for name in schema
            for ascii_only in (True, False)
        }

    def status(self, text: str) -> ArgumentStatus:
        """Classify a candidate by replaying the parser on its decoded text."""
        return self.check(text)[0]

    def check(self, text: str) -> tuple[ArgumentStatus, str]:
        """Classify a prefix and describe any rejection for the trace."""
        try:
            _PrefixParser(text).arguments(self.schema, self.key_spellings)
        except _Incomplete:
            return "incomplete", ""
        except _Invalid as error:
            return "invalid", str(error)
        except RecursionError:
            return "invalid", "JSON nesting exceeds the parser limit"
        return "complete", ""

    def active_parameter(self, text: str) -> str | None:
        """Return the known top-level key whose value is being filled."""
        parser = _PrefixParser(text)
        try:
            parser.arguments(self.schema, self.key_spellings)
        except _Incomplete:
            return parser.parameter
        except (_Invalid, RecursionError):
            return None
        return None


class _Incomplete(Exception):
    """Signal that the parser needs another character."""


class _Invalid(Exception):
    """Signal that the parser cannot consume the current prefix."""


@dataclass
class _PrefixParser:
    """Track the cursor for one speculative argument prefix."""

    text: str
    index: int = 0
    parameter: str | None = None

    def arguments(
        self,
        schema: dict[str, dict[str, str]],
        key_spellings: dict[str, str],
    ) -> None:
        """Require one value per schema key, in any order."""
        self.whitespace()
        self.expect("{")
        self.whitespace()
        remaining = key_spellings.copy()

        for field_index in range(len(schema)):
            if self.text.startswith("}", self.index):
                missing = ", ".join(sorted(set(remaining.values())))
                raise _Invalid(f"missing required keys: {missing}")
            if field_index:
                self.expect(",")
                self.parameter = None
                self.whitespace()

            name = self.key(remaining)
            self.parameter = name
            remaining.pop(json.dumps(name, ensure_ascii=False))
            remaining.pop(json.dumps(name), None)
            self.whitespace()
            self.expect(":")
            self.whitespace()
            try:
                self.value(schema[name]["type"])
            except _Invalid as error:
                raise _Invalid(f"{name!r}: {error}") from None
            self.whitespace()

        self.expect("}")
        self.whitespace()
        if self.index != len(self.text):
            raise _Invalid("extra text after the argument object")

    def key(self, remaining: dict[str, str]) -> str:
        """Consume a known key using a JSON spelling generated for it."""
        tail = self.text[self.index:]
        incomplete = False
        for spelling, name in remaining.items():
            if tail.startswith(spelling):
                self.index += len(spelling)
                return name
            incomplete |= spelling.startswith(tail)
        if incomplete:
            raise _Incomplete
        raise _Invalid("expected a remaining parameter name")

    def value(self, expected: str | None = None) -> None:
        """Consume a value of the expected type, or any nested JSON value."""
        char = self.peek()
        if char in "-" + DIGITS:
            if expected not in (None, "integer", "number"):
                raise _Invalid(f"expected {expected}, got a number")
            self.number(integer_only=expected == "integer")
            return

        actual = VALUE_TYPES.get(char)
        if actual is None:
            raise _Invalid(f"unexpected character {char!r} in a JSON value")
        if expected is not None and actual != expected:
            raise _Invalid(f"expected {expected}, got {actual}")

        if actual == "string":
            self.string()
        elif actual == "object":
            self.container("{", "}")
        elif actual == "array":
            self.container("[", "]")
        elif actual == "boolean":
            self.expect("true" if char == "t" else "false")
        else:
            self.expect("null")

    def container(self, opening: str, closing: str) -> None:
        """Consume a nested array or object with an unconstrained shape."""
        self.expect(opening)
        self.whitespace()
        if self.take_if(closing):
            return
        while True:
            if opening == "{":
                self.string()
                self.whitespace()
                self.expect(":")
                self.whitespace()
            self.value()
            self.whitespace()
            if self.take_if(closing):
                return
            self.expect(",")
            self.whitespace()

    def string(self) -> None:
        """Consume a JSON string including escaped characters."""
        state = _StringState.EXPECT_QUOTE
        hex_digits_remaining = 0
        while state is not _StringState.COMPLETE:
            next_state = _advance_string(
                state, self.peek(), hex_digits_remaining
            )
            if next_state is None:
                raise _Invalid("invalid JSON string or escape")
            self.index += 1
            state, hex_digits_remaining = next_state

    def number(self, integer_only: bool) -> None:
        """Consume a JSON number or the integer subset of its syntax."""
        start = self.index
        self.take_if("-")
        if not self.take_if("0"):
            self.digits()

        if integer_only:
            return

        has_fraction = self.take_if(".")
        if has_fraction:
            self.digits()
        has_exponent = self.take_if("eE")
        negative_exponent = False
        if has_exponent:
            negative_exponent = self.take_if("-")
            if not negative_exponent:
                self.take_if("+")
            self.digits()

        # A fraction can still get a negative exponent. An overflowing
        # positive exponent cannot recover by gaining more digits.
        number_ended = self.index < len(self.text)
        if has_exponent or (has_fraction and number_ended):
            finite = math.isfinite(float(self.text[start:self.index]))
            if not finite and (number_ended or not negative_exponent):
                raise _Invalid("number is not finite")

    def digits(self) -> None:
        """Consume at least one decimal digit."""
        if self.peek() not in DIGITS:
            raise _Invalid("expected a decimal digit")
        while self.take_if(DIGITS):
            pass

    def whitespace(self) -> None:
        """Consume JSON whitespace up to the next significant character."""
        while self.index < len(self.text):
            if self.text[self.index] not in JSON_WHITESPACE:
                break
            self.index += 1

    def expect(self, literal: str) -> None:
        """Consume a literal and recognize its incomplete prefixes."""
        for char in literal:
            if self.peek() != char:
                raise _Invalid(f"expected {char!r}, got {self.peek()!r}")
            self.index += 1

    def take_if(self, allowed: str) -> bool:
        """Consume an optional character from the supplied set."""
        if self.index < len(self.text) and self.text[self.index] in allowed:
            self.index += 1
            return True
        return False

    def peek(self) -> str:
        """Read the next character, or signal an incomplete prefix."""
        if self.index == len(self.text):
            raise _Incomplete
        return self.text[self.index]


class _StringState(Enum):
    """Name the states for consuming a JSON string one character at a time."""

    EXPECT_QUOTE = auto()
    IN_STRING = auto()
    AFTER_BACKSLASH = auto()
    IN_UNICODE_ESCAPE = auto()
    COMPLETE = auto()


SIMPLE_ESCAPES = {'"', "\\", "/", "b", "f", "n", "r", "t"}


def _advance_string(
    state: _StringState,
    char: str,
    hex_digits_remaining: int,
) -> tuple[_StringState, int] | None:
    """Consume a character and return the new state and escape counter."""
    if state is _StringState.EXPECT_QUOTE:
        if char == '"':
            return _StringState.IN_STRING, 0
        return None

    if state is _StringState.IN_STRING:
        if char == '"':
            return _StringState.COMPLETE, 0
        if char == "\\":
            return _StringState.AFTER_BACKSLASH, 0
        if ord(char) >= 32:
            return _StringState.IN_STRING, 0
        return None

    if state is _StringState.AFTER_BACKSLASH:
        if char in SIMPLE_ESCAPES:
            return _StringState.IN_STRING, 0
        if char == "u":
            return _StringState.IN_UNICODE_ESCAPE, 4

    if state is _StringState.IN_UNICODE_ESCAPE:
        if char in "0123456789abcdefABCDEF":
            hex_digits_remaining -= 1
            if hex_digits_remaining == 0:
                return _StringState.IN_STRING, 0
            return _StringState.IN_UNICODE_ESCAPE, hex_digits_remaining

    return None
