class TrieNode:
    def __init__(self):
        self.children: dict[str, "TrieNode"] = {}
        self.is_terminal: bool = False


def insert(root: TrieNode, word: str) -> None:
    current = root

    for char in word:
        if char not in current.children:
            current.children[char] = TrieNode()

        current = current.children[char]

    current.is_terminal = True

def test_trie() -> None:
    root = TrieNode()

    insert(root, "fn_add_numbers")
    insert(root, "fn_greet")

    # Both names share the first character.
    assert set(root.children) == {"f"}

    # Check shared prefix.
    f_node = root.children["f"]
    n_node = f_node.children["n"]
    underscore_node = n_node.children["_"]

    # Two different branches after fn_
    assert set(underscore_node.children) == {"a", "g"}

    # Root is not a complete function name.
    assert root.is_terminal is False

    print("Trie tests passed!")

if __name__ == "__main__":
        test_trie()
