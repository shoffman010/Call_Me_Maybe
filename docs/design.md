Parsing

- Validate JSON file with pydantic
- json package might have additional uses
- Check function_calling_tests.json to include "prompt" as key and "example" after as value
- then functions_definitions.json needs to be the schema of:
  - "name": "fn_add_numbers",
  - "description": "Add two numbers",
  - "parameters": {
    - "a": {
      - "type": "number"
    - any additonal parameters
  - "returns": " {
    - "type": "number"
- 