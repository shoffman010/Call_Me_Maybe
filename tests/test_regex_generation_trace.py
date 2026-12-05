"""Trace the effect of Qwen's chat formatting on regex argument generation."""

import json
import re
from heapq import nlargest
from pathlib import Path
from unittest.mock import Mock

from llm_sdk import Small_LLM_Model

from src.args_json_validator import Prompt, val_functions
from src.prompt_encoding import encode_input_params


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "Programming is fun"
EXPECTED = "Pr*gr*mm*ng *s f*n"


def has_closed_object(text: str) -> bool:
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


def trace_generation(model: Small_LLM_Model, label: str, prompt: str) -> str:
    """Print the actual greedy choice and its two nearest competitors."""
    print(f"\n=== {label} ===", flush=True)
    print(f"Prompt: {prompt!r}", flush=True)
    input_ids = model.encode(prompt)[0].tolist()
    generated_ids: list[int] = []
    for step in range(1, 129):
        logits = model.get_logits_from_input_ids(input_ids)
        top = nlargest(3, range(len(logits)), key=logits.__getitem__)
        chosen = top[0]
        scores = ", ".join(
            f"{token_id} {model.decode([token_id])!r}: {logits[token_id]:.2f}"
            for token_id in top
        )
        print(f"{step:3} chose {chosen:6} | {scores}", flush=True)
        input_ids.append(chosen)
        generated_ids.append(chosen)
        text = model.decode(generated_ids)
        if has_closed_object(text):
            break
    print(f"Generated: {text!r}", flush=True)
    return text


def apply_generated_arguments(text: str) -> str:
    """Read the first completed object, optionally inside a JSON fence."""
    fence = "```"
    json_text = text.strip()
    if json_text.startswith(f"{fence}json\n"):
        json_text = json_text.removeprefix(f"{fence}json\n")
        json_text = json_text.removesuffix(fence).rstrip()
    arguments = json.loads(json_text)
    assert arguments["source_string"] == SOURCE
    matches = [
        match.group()
        for match in re.finditer(arguments["regex"], SOURCE)
    ]
    print(f"Matches: {matches!r}", flush=True)
    print(f"Replacement: {arguments['replacement']!r}", flush=True)
    result = re.sub(arguments["regex"], arguments["replacement"], SOURCE)
    print(f"Substitution: {result!r}", flush=True)
    return result


def test_regex_generation_trace() -> None:
    definitions = val_functions(ROOT / "data/input/functions_definition.json")
    function = next(
        f for f in definitions if f.name == "fn_substitute_string_with_regex"
    )
    request = Prompt(prompt=f"Replace all vowels in '{SOURCE}' with asterisks")

    # Capture the production prompt before tokenization.
    capture = Mock(spec=Small_LLM_Model)
    capture.encode.side_effect = lambda text: text
    chat = encode_input_params(capture, request, function)
    system, _, rest = chat.removeprefix("<|im_start|>system\n").partition(
        "<|im_end|>\n"
    )
    user, _, _ = rest.removeprefix("<|im_start|>user\n").partition(
        "<|im_end|>\n"
    )
    assert user == request.prompt
    flat = f"System: {system}\nUser: {user}\nAssistant:"

    model = Small_LLM_Model()
    flat_output = trace_generation(model, "Plain format", flat)
    try:
        apply_generated_arguments(flat_output)
    except (
        AssertionError, KeyError, TypeError, ValueError, re.error
    ) as error:
        print("Plain output could not be used:", error)

    chat_output = trace_generation(model, "Qwen chat format", chat)
    assert apply_generated_arguments(chat_output) == EXPECTED
