#install

#run
# uv run -m /src

#test

#debug

#clean
# find . -type d -name "__pycache__" -exec rm -rf {}

#lint flake8 .
#mypy . --warn-return-any
# --warn-unused-ignores--ignore-missing-imports--disallow-untyped-defs
# --check-untyped-defs

#lint-strict
# mypy . --strict