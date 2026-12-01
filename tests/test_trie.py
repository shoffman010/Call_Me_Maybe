from pathlib import Path

from src.args_json_validator import val_functions
from src.trie import TrieNode, advance_node, insert


def collect_names(
    node: TrieNode,
    prefix: str = "",
) -> set[str]:
    names: set[str] = set()

    if node.is_terminal:
        names.add(prefix)

    for char, child in node.children.items():
        names.update(collect_names(child, prefix + char))

    return names


def test_collect_names_only_returns_terminal_paths() -> None:
    root = TrieNode()

    insert(root, "fn")
    insert(root, "fn_greet")
    insert(root, "fn_add_numbers")

    actual = collect_names(root)

    assert actual == {
        "fn",
        "fn_greet",
        "fn_add_numbers",
    }

    assert "f" not in actual
    assert "fn_" not in actual
    assert "fn_gre" not in actual


def test_empty_trie() -> None:
    root = TrieNode()

    assert root.children == {}
    assert root.is_terminal is False


def test_insert_function() -> None:
    root = TrieNode()
    insert(root, "fn_greet")

    current = root

    for char in "fn_greet":
        assert char in current.children
        current = current.children[char]

    assert current.is_terminal is True
    assert root.is_terminal is False


def test_shared_prefix() -> None:
    root = TrieNode()

    insert(root, "fn_add_numbers")

    shared = root.children["f"].children["n"].children["_"]

    insert(root, "fn_greet")

    assert shared is root.children["f"].children["n"].children["_"]
    assert set(shared.children) == {"a", "g"}


def test_terminal_node_with_children() -> None:
    root = TrieNode()

    insert(root, "fn")
    insert(root, "fn_greet")

    node = root.children["f"].children["n"]

    assert node.is_terminal is True
    assert "_" in node.children


def test_duplicate_insertion() -> None:
    root = TrieNode()
    insert(root, "fn_greet")

    original = root.children["f"]

    insert(root, "fn_greet")

    assert root.children["f"] is original


def test_multi_token_traversal() -> None:
    root = TrieNode()
    insert(root, "fn_add_numbers")
    insert(root, "fn_greet")

    node = advance_node(root, "fn_")
    assert node is not None

    # An invalid candidate must not affect node.
    assert advance_node(node, "xyz") is None

    # A valid continuation should still work.
    result = advance_node(node, "greet")
    assert result is not None
    assert result.is_terminal is True

    # The intermediate prefix remains nonterminal.
    assert node.is_terminal is False


def test_trie_matches_function_definitions() -> None:
    root = TrieNode()

    definitions_path = (
        Path(__file__).resolve().parents[1]
        / "data/input/functions_definition.json"
    )
    functions = val_functions(definitions_path)

    expected = {function.name for function in functions}

    for function in functions:
        insert(root, function.name)

    actual = collect_names(root)

    print("\nFunctions discovered in trie:")
    for name in sorted(actual):
        print(f"  {name}")

    print("Missing:", sorted(expected - actual))
    print("Unexpected:", sorted(actual - expected))

    assert len(expected) == len(functions)
    assert actual == expected
