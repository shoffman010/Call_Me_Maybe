"""Record constrained generation and show it as live or offline replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING
import webbrowser

from .showcase_live import LiveFeed, serve_live

if TYPE_CHECKING:
    from src.args_json_validator import Function, Prompt
    from src.generation_trace import RunTrace


TEMPLATE = Path(__file__).with_name("showcase.html")
TRACE_SLOT = "__CALL_ME_MAYBE_TRACE__"


def render_page(data: dict[str, object]) -> str:
    """Embed input data as JSON, never as executable markup."""
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False)
    payload = payload.replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(TRACE_SLOT, payload, 1)


def render_replay(
    trace: RunTrace, destination: Path, *, runtime_ms: int | None = None,
) -> None:
    """Write a self-contained offline replay."""
    data: dict[str, object] = {
        "model": trace.model,
        "calls": [asdict(call) for call in trace.calls],
        "runtime_ms": runtime_ms,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_page(data), encoding="utf-8")


def record(
    prompts: list[Prompt], functions: list[Function], path: Path,
    *, feed: LiveFeed, started_at: float,
) -> None:
    from llm_sdk import Small_LLM_Model

    from src.generation_trace import RunTrace
    from src.main import MODEL_NAME, generate_outputs
    from src.run_display import RunDisplay

    trace = RunTrace(model=MODEL_NAME, publish=feed.publish)
    display = RunDisplay(len(prompts), len(functions))
    trace.emit("loading", total=len(prompts))
    model = Small_LLM_Model(model_name=MODEL_NAME)
    trace.emit("ready")
    display.model_ready(MODEL_NAME.rsplit("/", 1)[-1])
    generate_outputs(model, prompts, functions, display=display, trace=trace)
    runtime_ms = round((perf_counter() - started_at) * 1000)
    trace.emit("generation_complete", runtime_ms=runtime_ms)
    print(f"Full runtime (through final arguments): {runtime_ms / 1000:.3f}s",
          flush=True)
    render_replay(trace, path, runtime_ms=runtime_ms)
    trace.emit("saved", total=len(trace.calls), runtime_ms=runtime_ms)
    print(f"\nReplay saved to {path}", flush=True)


def open_browser(url: str) -> None:
    try:
        if webbrowser.open_new(url):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f"Open in your browser: {url}", flush=True)


def live_run(
    prompts: list[Prompt], functions: list[Function], path: Path,
    *, no_open: bool, started_at: float,
) -> None:
    from src.main import MODEL_NAME

    log_path = path.with_suffix(".events.jsonl")
    readable_path = path.with_suffix(".inference.log")
    page = render_page({"model": MODEL_NAME, "calls": [], "live": True,
                        "total": len(prompts)})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        log_path.open("w", encoding="utf-8") as log,
        readable_path.open("w", encoding="utf-8") as readable,
    ):
        feed = LiveFeed(log, readable_log=readable, started_at=started_at)
        with serve_live(page, feed) as url:
            print(f"Live showcase: {url}", flush=True)
            print(f"Inference log: {readable_path}", flush=True)
            print(f"Structured log: {log_path}", flush=True)
            if not no_open:
                open_browser(url)
            run_and_wait(prompts, functions, path, feed, started_at)


def run_and_wait(
    prompts: list[Prompt], functions: list[Function], path: Path,
    feed: LiveFeed, started_at: float,
) -> None:
    """Keep the live view available until the terminal session is stopped."""
    done = False
    try:
        record(prompts, functions, path, feed=feed,
               started_at=started_at)
        done = True
        print("Live run finished. Press Ctrl+C to stop the local server.",
              flush=True)
        Event().wait()
    except KeyboardInterrupt:
        if not done:
            feed.publish({"kind": "stopped"})
        print("\nLocal showcase stopped.")
    except Exception as exc:
        feed.publish({"kind": "error", "message": str(exc)})
        print(f"\nGeneration failed: {exc}", flush=True)
        print("Press Ctrl+C to stop the local server.", flush=True)
        try:
            Event().wait()
        except KeyboardInterrupt:
            pass
        raise


def main() -> None:
    started_at = perf_counter()
    from src.args_json_validator import val_functions, val_prompt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--functions", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    try:
        prompts = val_prompt(args.input)
        functions = val_functions(args.functions)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    try:
        live_run(prompts, functions, args.html, no_open=args.no_open,
                 started_at=started_at)
    except Exception as exc:
        parser.exit(1, f"Could not create the showcase: {exc}\n")


if __name__ == "__main__":
    main()
