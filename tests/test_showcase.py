"""Verify replay serialization and inference logs."""

import json
from pathlib import Path
import re

from scripts.showcase import render_replay
from src.args_json_validator import Function
from src.generation_trace import RunTrace


def test_replay_preserves_data_as_text(tmp_path: Path) -> None:
    prompt = "Label five items. </script><script>void 0</script>"
    function = Function(
        name="fn_label",
        description="Label a count of items.",
        parameters={"count": {"type": "integer"}},
        returns={"type": "null"},
    )
    trace = RunTrace(model="test")
    trace.start_call(prompt, function)
    path = tmp_path / "replay.html"
    render_replay(trace, path, runtime_ms=1250)
    html = path.read_text(encoding="utf-8")
    match = re.search(
        r'<script type="application/json" id="trace">(.*?)</script>',
        html,
    )
    assert match is not None
    assert "<" not in match.group(1)
    data = json.loads(match.group(1))
    assert data["calls"][0]["prompt"] == prompt
    assert data["runtime_ms"] == 1250
    assert "__CALL_ME_MAYBE_TRACE__" not in html


def test_live_feed_flushes_ordered_inference_events(tmp_path: Path) -> None:
    from scripts.showcase_live import LiveFeed

    path = tmp_path / "showcase.events.jsonl"
    text_path = tmp_path / "showcase.inference.log"
    with (
        path.open("w", encoding="utf-8") as log,
        text_path.open("w", encoding="utf-8") as readable,
    ):
        feed = LiveFeed(log, readable_log=readable)
        feed.publish({"kind": "loading", "total": 1})
        first = json.loads(path.read_text(encoding="utf-8"))
        assert first["kind"] == "loading"
        feed.publish({
            "kind": "logits", "stage": "Arguments", "step": 1,
            "elapsed_ms": 14, "vocab_size": 5,
        })
        feed.publish({"kind": "saved", "total": 1})
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [event["event"] for event in lines] == [1, 2, 3]
        assert [event["kind"] for event in lines] == [
            "loading", "logits", "saved",
        ]
        assert [event["run_elapsed_ms"] for event in lines] == sorted(
            event["run_elapsed_ms"] for event in lines
        )
        assert feed.since(1) == lines[1:]

        human_log = text_path.read_text(encoding="utf-8")
        assert "Loading the model for 1 prompt(s)." in human_log
        assert "returned 5 token scores in 14 ms" in human_log
        assert lines[1]["summary"] in human_log
