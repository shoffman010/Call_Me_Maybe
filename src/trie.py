from __future__ import annotations

from pydantic import BaseModel, Field


class TrieNode(BaseModel):
    """Store character edges and whether a function name ends at this node."""

    children: dict[str, TrieNode] = Field(default_factory=dict)
    is_terminal: bool = False


def insert(root: TrieNode, word: str) -> None:
    """Insert a function name and mark its final node as terminal."""
    current = root

    for char in word:
        if char not in current.children:
            current.children[char] = TrieNode()

        current = current.children[char]

    current.is_terminal = True


def advance_node(
    node: TrieNode,
    token: str,
) -> TrieNode | None:
    """Follow all token characters and return None for an invalid path."""
    current = node

    if token == "":
        return None

    for char in token:
        if char not in current.children:
            return None
        current = current.children[char]

    return current
