# Call Me Maybe

### Parsing

Command line argument parsing is managed through argparse.
JSON file validation through Pydantic.
Paths are taken by adding flags:
- --functions_definition,
- --input,
- --output.

The command line arguments are parsed through argparse, to ensure correct usage, with help features.\
- --functions_definition has a default, as path to [data/input/functions_definition.json]
- --input has a default, as path to [data/input/function_calling_tests.json]
- --output needs to be set, otherwise an error occurs.


