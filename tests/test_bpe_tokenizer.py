"""Compare the bonus prompt encoder against the supplied Qwen SDK."""

from pathlib import Path

import pytest

from llm_sdk import Small_LLM_Model
from src.args_json_validator import Prompt, val_functions
from src.bpe_tokenizer import QwenBPETokenizer, _byte_symbols, _merge
from src.prompt_encoding import encode_input_func, encode_input_params


ROOT = Path(__file__).resolve().parents[1]


def test_best_rank_wins_and_replacement_does_not_overlap() -> None:
    """Rank, not position, chooses the pair; replacement consumes two."""
    assert _merge("abc", {("b", "c"): 0, ("a", "b"): 1}) == ["a", "bc"]
    assert _merge("aaa", {("a", "a"): 0}) == ["aa", "a"]


def test_byte_mapping_is_one_to_one() -> None:
    """Byte-level chunks preserve every byte, including spaces and accents."""
    symbols = _byte_symbols()
    assert len(symbols) == len(set(symbols.values())) == 256
    assert symbols[32] == "Ġ"
    assert "".join(symbols[b] for b in "é".encode("utf-8")) == "Ã©"


@pytest.fixture(scope="module")
def sdk() -> Small_LLM_Model:
    """Use one real SDK instance for all parity cases."""
    return Small_LLM_Model()


@pytest.fixture(scope="module")
def encoder(sdk: Small_LLM_Model) -> QwenBPETokenizer:
    """Build the custom encoder using the model's public asset accessor."""
    return QwenBPETokenizer.from_file(Path(sdk.get_path_to_tokenizer_file()))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello banana",
        "  Hello\tworld\r\n\n  ",
        "café cafe\u0301 Ελληνικά العربية 中文 👋🏽🙂",
        '{"a": 40.0, "b": 2.0}',
        "hola\u00a0mundo\u2003hello",
        "don't 'HELLO' and he'S 123",
        "<|im_start|>system\nHello<|im_end|>\n<think>\n\n</think>",
        "before<think></think><tool_call>𐐷</tool_call>after",
        "<|endoftext|>",
    ],
)
def test_encoder_matches_sdk(
    sdk: Small_LLM_Model, encoder: QwenBPETokenizer, text: str,
) -> None:
    """Compare exact ID sequences, not just decoded text."""
    assert encoder.encode(text) == sdk.encode(text)[0].tolist()


def test_both_app_prompt_paths_match_sdk(
    sdk: Small_LLM_Model, encoder: QwenBPETokenizer,
) -> None:
    """Check selection, plain arguments, and chat-formatted arguments."""
    definitions = val_functions(ROOT / "data/input/functions_definition.json")
    by_name = {function.name: function for function in definitions}
    math_prompt = Prompt(prompt="What is the sum of 2 and 3?")
    regex_prompt = Prompt(prompt="Replace all vowels in 'café' with *")
    math_fn = by_name["fn_add_numbers"]
    regex_fn = by_name["fn_substitute_string_with_regex"]
    assert encode_input_func(encoder, definitions, math_prompt) == (
        encode_input_func(sdk, definitions, math_prompt)[0].tolist()
    )
    assert encode_input_params(encoder, math_prompt, math_fn) == (
        encode_input_params(sdk, math_prompt, math_fn)[0].tolist()
    )
    chat_ids = encode_input_params(encoder, regex_prompt, regex_fn)
    sdk_chat = encode_input_params(sdk, regex_prompt, regex_fn)
    assert chat_ids == sdk_chat[0].tolist()
    for marker in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        assert encoder.added_tokens[marker] in chat_ids
