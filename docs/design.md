Parsing

Validate JSON file with pydantic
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

Constrained decoding
- Program needs to know current state of the json file
- Loop until total amount of prompts are put in
- inside it needs to loop through to first find opening
  {/n
  "prompt": "actual prompt",\n
  "name": "fn_add_numbers",\n
  "parameters": {"a": 2.0, "b": 3.0}\n
  },
  ...