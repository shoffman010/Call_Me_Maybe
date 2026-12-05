"""Readable terminal output for a run of the function-calling CLI."""

from collections.abc import Mapping
import json
import os
from pathlib import Path
import shutil
import sys

from .args_json_validator import Function


TITLE = "Call Me Maybe"
BANNER = (
    " ████  ███  ██    ██      ██ ██ █████   ██ ██  ███  ██ ██ ████  █████",
    "██    ██ ██ ██    ██      █████ ██      █████ ██ ██ ██ ██ ██ ██ ██",
    "██    █████ ██    ██      █████ ████    █████ █████  ███  ████  ████",
    "██    ██ ██ ██    ██      ██ ██ ██      ██ ██ ██ ██   █   ██ ██ ██",
    " ████ ██ ██ █████ █████   ██ ██ █████   ██ ██ ██ ██   █   ████  █████",
)


class RunDisplay:
    """Report each stage without mixing terminal text into the output JSON."""

    def __init__(self, total_prompts: int, total_functions: int) -> None:
        self.total_prompts = total_prompts
        self.width = max(2, len(str(total_prompts)))
        self.seen_functions: set[str] = set()
        interactive = sys.stdout.isatty()
        wide = shutil.get_terminal_size().columns >= max(map(len, BANNER))
        heading = "\n".join(BANNER) if interactive and wide else TITLE
        self.use_color = interactive and "NO_COLOR" not in os.environ
        if self.use_color:
            heading = f"\033[1;36m{heading}\033[0m"
        print(heading)
        prompts = "prompt" if total_prompts == 1 else "prompts"
        functions = "function" if total_functions == 1 else "functions"
        print(f"{total_prompts} {prompts} · {total_functions} available "
              f"{functions}", flush=True)

    def model_ready(self, name: str) -> None:
        print(f"Model ready: {name}", flush=True)

    def prompt(self, index: int, text: str) -> None:
        first, *rest = text.splitlines() or [""]
        count = f"{index:0{self.width}}/{self.total_prompts:0{self.width}}"
        label = "  Prompt:     "
        print(f"\n[{count}]\n{label}{first}")
        for line in rest:
            print(f"{' ' * len(label)}{line}")
        sys.stdout.flush()

    def function(self, function: Function) -> None:
        print(f"  Function:   {function.name}", flush=True)
        if function.name in self.seen_functions:
            return
        self.seen_functions.add(function.name)
        description = " ".join(function.description.split())
        if description:
            print(f"  Purpose     {description}", flush=True)
        fields = ", ".join(
            f"{name} ({field['type']})"
            for name, field in function.parameters.items()
        )
        constraint = (
            f"Required arguments: {fields}" if fields else "No arguments"
        )
        print(f"  Constraint  {constraint}", flush=True)

    def arguments(self, arguments: Mapping[str, object]) -> None:
        values = json.dumps(
            dict(arguments), ensure_ascii=False, allow_nan=False
        )
        print(f"  Arguments:  {values}")
        self.schema_result(matches=True)

    def schema_result(self, *, matches: bool) -> None:
        """Show the validation outcome with color only on terminals."""
        message = ("Arguments match the schema" if matches
                   else "No arguments matching the schema")
        if self.use_color:
            color = 32 if matches else 31
            message = f"\033[{color}m{message}\033[0m"
        print(f"  Result:     {message}", flush=True)

    def saved(self, path: Path, count: int) -> None:
        calls = "call" if count == 1 else "calls"
        print(f"\n{count} generated {calls} saved to {path}")
        print("Calls were generated, not executed.", flush=True)

    def runtime(self, seconds: float) -> None:
        """Show the elapsed program time against the 15-minute mark."""
        minutes, milliseconds = divmod(int(seconds * 1000), 60_000)
        duration = f"{minutes:02d}:{milliseconds / 1000:06.3f}"
        below_limit = seconds < 15 * 60
        verdict = ("under 15 minutes" if below_limit
                   else "15-minute mark reached")
        print(f"Runtime: {duration} / 15:00 ({verdict})", flush=True)
