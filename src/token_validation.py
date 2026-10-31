def json_object_complete(text: str) -> bool:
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
