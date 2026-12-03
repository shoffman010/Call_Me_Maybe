"""Encode text using the supplied Qwen byte-level BPE configuration."""

import json
from pathlib import Path
import re
import unicodedata
from collections.abc import Iterator
from typing import Self

import regex


Pair = tuple[str, str]


def _byte_symbols() -> dict[int, str]:
    """Build the reversible GPT-2 byte-to-symbol map used by Qwen."""
    visible = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    symbols = {byte: chr(byte) for byte in visible}
    next_symbol = 256
    for byte in range(256):
        if byte not in symbols:
            symbols[byte] = chr(next_symbol)
            next_symbol += 1
    return symbols


def _merge(piece: str, ranks: dict[Pair, int]) -> list[str]:
    """Apply the best-ranked adjacent pair, then rescan until no rule fits."""
    pieces = list(piece)
    while len(pieces) > 1:
        best_pair: Pair | None = None
        best_rank: int | None = None
        for pair in zip(pieces, pieces[1:]):
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_pair, best_rank = pair, rank
        if best_pair is None:
            break

        merged: list[str] = []
        index = 0
        while index < len(pieces):
            if (
                index + 1 < len(pieces)
                and (pieces[index], pieces[index + 1]) == best_pair
            ):
                merged.append(best_pair[0] + best_pair[1])
                index += 2
            else:
                merged.append(pieces[index])
                index += 1
        pieces = merged
    return pieces


class QwenBPETokenizer:
    """Encode Qwen3 text without calling the SDK's tokenizer engine."""

    def __init__(
        self,
        vocab: dict[str, int],
        merge_ranks: dict[Pair, int],
        split_pattern: str,
        added_tokens: dict[str, int],
    ) -> None:
        """Compile splitting rules and keep the pretrained token tables."""
        self.vocab = vocab
        self.merge_ranks = merge_ranks
        self.byte_symbols = _byte_symbols()
        self.split_pattern = regex.compile(split_pattern)
        self.added_tokens = added_tokens
        # The alternatives are literal; try the longest one first for ties
        # at the same position. Whitespace is not absorbed around Qwen tags.
        literals = sorted(added_tokens, key=len, reverse=True)
        pattern = "|".join(map(re.escape, literals))
        self.added_pattern = re.compile(pattern) if pattern else None

    @classmethod
    def from_file(cls, path: Path) -> Self:
        """Load the Qwen3 tokenizer snapshot; reject unsupported settings."""
        config = json.loads(path.read_text(encoding="utf-8"))
        model = config["model"]
        unsupported = (
            "dropout", "unk_token", "continuing_subword_prefix",
            "end_of_word_suffix", "byte_fallback", "ignore_merges",
        )
        if model["type"] != "BPE":
            raise ValueError("Expected Qwen's BPE model")
        if any(map(model.get, unsupported)):
            raise ValueError("Unsupported Qwen BPE options")
        if config["normalizer"] != {"type": "NFC"}:
            raise ValueError("Expected Qwen's NFC normalizer")

        pre_tokenizer = config["pre_tokenizer"]
        steps = pre_tokenizer["pretokenizers"]
        if pre_tokenizer["type"] != "Sequence" or len(steps) != 2:
            raise ValueError("Expected a Qwen regex split and byte mapping")
        split, byte_level = steps
        if (
            split["type"] != "Split"
            or split["behavior"] != "Isolated"
            or split["invert"]
            or byte_level["type"] != "ByteLevel"
            or byte_level["add_prefix_space"]
            or byte_level["use_regex"]
            or config["post_processor"]["type"] != "ByteLevel"
        ):
            raise ValueError("Unsupported Qwen pre-/post-tokenization rules")

        ranks: dict[Pair, int] = {}
        for rank, pair in enumerate(model["merges"]):
            left, right = pair.split() if isinstance(pair, str) else pair
            ranks[(left, right)] = rank

        added_tokens: dict[str, int] = {}
        for token in config["added_tokens"]:
            if any(token[key] for key in (
                "normalized", "single_word", "lstrip", "rstrip",
            )):
                raise ValueError("Expected Qwen's literal added tokens")
            added_tokens[token["content"]] = token["id"]

        return cls(
            model["vocab"], ranks, split["pattern"]["Regex"], added_tokens
        )

    def encode(self, text: str) -> list[int]:
        """Return Qwen token IDs, without automatically adding any tokens."""
        ids: list[int] = []
        cursor = 0
        if self.added_pattern is not None:
            for marker in self.added_pattern.finditer(text):
                ids.extend(self._encode_plain(text[cursor:marker.start()]))
                ids.append(self.added_tokens[marker.group()])
                cursor = marker.end()
        ids.extend(self._encode_plain(text[cursor:]))
        return ids

    def _encode_plain(self, text: str) -> Iterator[int]:
        """Normalize and merge each ordinary pre-tokenized chunk separately."""
        text = unicodedata.normalize("NFC", text)
        for chunk in self._chunks(text):
            symbols = "".join(
                self.byte_symbols[byte] for byte in chunk.encode("utf-8")
            )
            for piece in _merge(symbols, self.merge_ranks):
                yield self.vocab[piece]

    def _chunks(self, text: str) -> Iterator[str]:
        """Preserve both regex matches and any unmatched spans."""
        cursor = 0
        for match in self.split_pattern.finditer(text):
            if cursor < match.start():
                yield text[cursor:match.start()]
            yield match.group()
            cursor = match.end()
        if cursor < len(text):
            yield text[cursor:]
