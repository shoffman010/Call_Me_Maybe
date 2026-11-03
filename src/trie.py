class TrieNode:
    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_terminal: bool = False


def insert(root: TrieNode, word: str) -> None:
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
    current = node

    if token == "":
        return None

    for char in token:
        if char not in current.children:
            return None
        current = current.children[char]

    return current
