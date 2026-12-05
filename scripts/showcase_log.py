"""Describe structured showcase events in a plain-text inference diary."""

import json
from typing import TypedDict, cast


class TrialData(TypedDict):
    rank: int
    token_id: int
    decoded: str
    status: str | None
    reason: str


class StepData(TypedDict):
    before: str
    after: str
    parameter: str | None
    candidates: list[TrialData]


def describe(event: dict[str, object]) -> tuple[str, list[str]]:
    """Explain one actual event without adding assumptions about inference."""
    kind = event["kind"]
    if kind == "loading":
        return f"Loading the model for {event['total']} prompt(s).", []
    if kind == "ready":
        return "Model weights loaded and ready.", []
    if kind == "prompt":
        text = json.dumps(event["prompt"])
        return f"Prompt {event['number']}/{event['total']}: {text}", []
    if kind == "inference":
        return (
            f"{event['stage']} step {event['step']}: asking Qwen to score the "
            f"next token from {event['tokens']} context tokens.", []
        )
    if kind == "logits":
        return (
            f"{event['stage']} step {event['step']}: Qwen returned "
            f"{event['vocab_size']} token scores in {event['elapsed_ms']} ms. "
            "Checking candidates in descending score order.", []
        )
    if kind == "selected":
        function = cast(dict[str, object], event["function"])
        return (
            f"Selected function {function['name']}.",
            [f"Function definition: {json.dumps(function)}"],
        )
    if kind == "step":
        return describe_step(cast(StepData, event["data"]))
    if kind == "result":
        arguments = json.dumps(event["arguments"])
        return f"Final validated arguments: {arguments}", []
    if kind == "generation_complete":
        return (
            f"Generation finished in {event['runtime_ms']} ms from startup "
            "through the last arguments, before saving the replay.", []
        )
    if kind == "saved":
        total = event["total"]
        return f"Offline replay saved for {total} captured call(s).", []
    if kind == "error":
        return "Generation stopped with an error.", [
            json.dumps(event["message"]),
        ]
    if kind == "stopped":
        return "Run cancelled before completion.", []
    return str(kind), []


def describe_step(step: StepData) -> tuple[str, list[str]]:
    candidates = step["candidates"]
    winner = candidates[-1]
    description = (
        f"Accepted token {winner['token_id']} at rank {winner['rank']} "
        f"({winner['status']}); {len(candidates)} candidate(s) tried."
    )
    details = [
        f"Before: {json.dumps(step['before'])}",
        f"After:  {json.dumps(step['after'])}",
    ]
    if step["parameter"] is not None:
        details.append(f"Active parameter: {step['parameter']}")
    for trial in candidates:
        status = trial["status"]
        if status is None:
            decision = "SKIP (not checked)"
        elif status == "invalid":
            decision = "REJECT (invalid)"
        else:
            decision = f"ACCEPT ({status})"
        reason = f": {trial['reason']}" if trial["reason"] else ""
        details.append(
            f"Rank {trial['rank']}, token {trial['token_id']} "
            f"{json.dumps(trial['decoded'])}: {decision}{reason}"
        )
    return description, details
