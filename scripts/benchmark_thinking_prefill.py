"""Measure the empty thinking prefill on three bundled regex prompts."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from llm_sdk import Small_LLM_Model

from src.args_json_validator import Function, Prompt, val_functions, val_prompt
from src.generation_trace import CallTrace, CandidateTrial
from src.main import (
    MAX_ARGUMENT_TOKENS,
    MODEL_NAME,
    ArgumentGenerationError,
    _generate_arguments,
)
from src.prompt_encoding import (
    EncodedInput,
    ModelSDK,
    SDKPromptEncoder,
    TextEncoder,
    encode_input_params,
)


ROOT = Path(__file__).resolve().parents[1]
PREFILL = "<think>\n\n</think>\n\n"
ASSISTANT_TURN = "<|im_start|>assistant\n"
# Qwen3-0.6B generation_config.json lists these two EOS IDs.
EOS = {151645: "<|im_end|>", 151643: "<|endoftext|>"}
MARKER_PREVIEWS = {**EOS, 151667: "<think>", 151668: "</think>"}
RAW_MAX_TOKENS = 192
REGEX_FUNCTION = "fn_substitute_string_with_regex"


@dataclass(frozen=True)
class Case:
    """Prespecify what counts as correct on one supplied regex prompt."""

    name: str
    prompt: str
    source: str
    replacement: str
    expected_text: str


CASES = (
    Case(
        "numbers",
        "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
        "Hello 34 I'm 233 years old",
        "NUMBERS",
        "Hello NUMBERS I'm NUMBERS years old",
    ),
    Case(
        "vowels",
        "Replace all vowels in 'Programming is fun' with asterisks",
        "Programming is fun",
        "*",
        "Pr*gr*mm*ng *s f*n",
    ),
    Case(
        "cat",
        "Substitute the word 'cat' with 'dog' in "
        "'The cat sat on the mat with another cat'",
        "The cat sat on the mat with another cat",
        "dog",
        "The dog sat on the mat with another dog",
    ),
)


class PrefillEncoder:
    """Change only the assistant suffix before SDK tokenization."""

    def __init__(
        self, encoder: TextEncoder[list[int]], with_prefill: bool,
    ) -> None:
        self.encoder = encoder
        self.with_prefill = with_prefill
        self.prompt_tokens = 0

    def encode(self, text: str, /) -> list[int]:
        if not text.endswith(ASSISTANT_TURN + PREFILL):
            raise ValueError("The bundled regex prompt's prefill has changed")
        if not self.with_prefill:
            text = text.removesuffix(PREFILL)
        ids = self.encoder.encode(text)
        self.prompt_tokens = len(ids)
        return ids


class TimedModel:
    """Collect SDK inference time without modifying logits or model state."""

    def __init__(self, model: ModelSDK) -> None:
        self.model = model
        self.calls = 0
        self.inference_seconds = 0.0

    def encode(self, text: str, /) -> EncodedInput:
        return self.model.encode(text)

    def decode(self, ids: list[int], /) -> str:
        return self.model.decode(ids)

    def get_logits_from_input_ids(
        self, input_ids: list[int], /,
    ) -> list[float]:
        start = perf_counter()
        logits = self.model.get_logits_from_input_ids(input_ids)
        self.inference_seconds += perf_counter() - start
        self.calls += 1
        return logits


@dataclass(frozen=True)
class Success:
    """Record whether the generated arguments produce the expected result."""

    correct: bool
    actual: str | None


def check_substitution(
    case: Case, arguments: dict[str, object] | None,
) -> Success:
    if arguments is None:
        return Success(False, None)
    source = arguments.get("source_string")
    pattern = arguments.get("regex")
    replacement = arguments.get("replacement")
    if not (
        isinstance(source, str)
        and isinstance(pattern, str)
        and isinstance(replacement, str)
    ):
        return Success(False, None)
    try:
        actual = re.sub(pattern, replacement, source)
    except (IndexError, re.error):
        return Success(False, None)
    return Success(
        source == case.source and replacement == case.replacement
        and actual == case.expected_text,
        actual,
    )


@dataclass(frozen=True)
class Result:
    """Retain measured data without retaining every rejected candidate."""

    prompt_tokens: int
    calls: int
    rejected: int
    first: CandidateTrial | None
    first_accepted: CandidateTrial | None
    elapsed: float
    inference: float
    success: Success
    error: str | None


def run(
    model: ModelSDK, function: Function, prompt: Prompt,
    case: Case, with_prefill: bool,
) -> Result:
    encoder = PrefillEncoder(SDKPromptEncoder(model), with_prefill)
    timed = TimedModel(model)
    trace = CallTrace(prompt.prompt, function.model_dump(mode="json"))
    error = None
    arguments = None
    start = perf_counter()
    try:
        arguments = _generate_arguments(
            timed, encoder, prompt, function, trace=trace,
        )
    except ArgumentGenerationError as err:
        error = str(err)
    elapsed = perf_counter() - start

    first_step = trace.steps[0].candidates if trace.steps else []
    first = first_step[0] if first_step else None
    first_accepted = next(
        (c for c in first_step if c.status in ("complete", "incomplete")),
        None,
    )
    rejected = sum(
        c.status in (None, "invalid")
        for step in trace.steps for c in step.candidates
    )
    return Result(
        encoder.prompt_tokens, timed.calls, rejected, first, first_accepted,
        elapsed, timed.inference_seconds, check_substitution(case, arguments),
        error,
    )


@dataclass(frozen=True)
class RawResult:
    """Capture a greedy continuation separately from the input prompt."""

    prompt_tokens: int
    generated_ids: list[int]
    pieces: list[str]
    text: str
    eos: int | None
    elapsed: float
    inference: float


def run_raw(
    model: ModelSDK, function: Function, prompt: Prompt,
    with_prefill: bool, max_tokens: int,
) -> RawResult:
    """Follow top logits until newly generated EOS or the safety cap."""
    encoder = PrefillEncoder(SDKPromptEncoder(model), with_prefill)
    timed = TimedModel(model)
    generated: list[int] = []
    eos = None
    start = perf_counter()
    input_ids = encode_input_params(encoder, prompt, function)
    for _ in range(max_tokens):
        logits = timed.get_logits_from_input_ids(input_ids)
        token = max(range(len(logits)), key=logits.__getitem__)
        generated.append(token)
        input_ids.append(token)
        if token in EOS:
            eos = token
            break
    elapsed = perf_counter() - start
    pieces = [
        MARKER_PREVIEWS[i] if i in MARKER_PREVIEWS else model.decode([i])
        for i in generated
    ]
    content = generated if eos is None else generated[:-1]
    return RawResult(
        encoder.prompt_tokens, generated, pieces, model.decode(content),
        eos, elapsed, timed.inference_seconds,
    )


def print_raw(row: RawResult, max_tokens: int) -> None:
    stop = (
        f"EOS {EOS[row.eos]} (ID {row.eos})" if row.eos is not None
        else f"token cap ({max_tokens}); EOS not reached"
    )
    print(f"    wall {row.elapsed:.2f}s; logits {row.inference:.2f}s;"
          f" input tokens {row.prompt_tokens};"
          f" generated tokens {len(row.generated_ids)}")
    print(f"    stop: {stop}")
    print("    Generated tokens only (isolated piece previews):")
    for step, (token, piece) in enumerate(
        zip(row.generated_ids, row.pieces, strict=True), 1
    ):
        print(f"      {step:>3}  ID {token:>6}  {piece!r}")
    print("    --- full continuation (decoded together; no input/EOS) ---")
    print(row.text)
    print("    --- end continuation ---", flush=True)


def candidate_text(candidate: CandidateTrial | None) -> str:
    if candidate is None:
        return "none"
    return (
        f"ID {candidate.token_id}, rank {candidate.rank}, "
        f"{candidate.decoded!r}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", choices=["all", *(c.name for c in CASES)],
                        default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", action="store_true",
                        help="Run both arms once on the first selected prompt")
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"],
                        default="cpu")
    parser.add_argument("--mode", choices=["constrained", "raw"],
                        default="constrained")
    parser.add_argument("--max-tokens", type=int, default=RAW_MAX_TOKENS,
                        help="Generation cap for raw mode only")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    raw = args.mode == "raw"
    cap = args.max_tokens if raw else MAX_ARGUMENT_TOKENS
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    files = ROOT / "data" / "input"
    functions = val_functions(files / "functions_definition.json")
    function = next((f for f in functions if f.name == REGEX_FUNCTION), None)
    if function is None:
        parser.error(f"Missing bundled function: {REGEX_FUNCTION}")
    prompts = {p.prompt: p for p in val_prompt(
        files / "function_calling_tests.json"
    )}
    selected = [c for c in CASES if args.prompt in ("all", c.name)]
    if not all(c.prompt in prompts for c in selected):
        parser.error("The bundled benchmark prompts have changed")

    print(f"{MODEL_NAME} | mode={args.mode} | device={args.device} | cap={cap}"
          f" | repeats={args.repeats} | warmup={args.warmup}", flush=True)
    model: ModelSDK = Small_LLM_Model(
        model_name=MODEL_NAME,
        device=None if args.device == "auto" else args.device,
    )
    if args.warmup:
        case = selected[0]
        print(f"Untimed warmup on {case.name}, both variants", flush=True)
        for variant in (True, False):
            if raw:
                run_raw(model, function, prompts[case.prompt], variant, cap)
            else:
                run(model, function, prompts[case.prompt], case, variant)

    results: dict[bool, list[Result]] = {True: [], False: []}
    for index, case in enumerate(selected):
        print(f"\nPrompt {index + 1}/{len(selected)}: {case.name}", flush=True)
        for repeat in range(args.repeats):
            if args.repeats > 1:
                print(f"  Repeat {repeat + 1}/{args.repeats}", flush=True)
            with_first = (repeat + index) % 2 == 0
            arms = (with_first, not with_first)
            for variant in arms:
                label = "with" if variant else "without"
                print(f"  {label} prefill:", flush=True)
                if raw:
                    raw_row = run_raw(
                        model, function, prompts[case.prompt], variant, cap,
                    )
                    print_raw(raw_row, cap)
                    continue
                row = run(model, function, prompts[case.prompt], case, variant)
                results[variant].append(row)
                print(
                    f"    wall {row.elapsed:.2f}s; logits {row.inference:.2f}s"
                    f"; input tokens {row.prompt_tokens}; calls {row.calls}"
                    f"; rejected candidates {row.rejected}"
                )
                print(f"    first proposed: {candidate_text(row.first)}")
                accepted = candidate_text(row.first_accepted)
                print(f"    first accepted: {accepted}")
                if row.error is not None:
                    print(f"    decoding failed: {row.error}")
                print(f"    correct substitution: {row.success.correct};"
                      f" actual: {row.success.actual!r}", flush=True)

    if raw:
        return
    print("Summary (wall medians include decoding failures):")
    for variant, rows in results.items():
        label = "with" if variant else "without"
        correct = sum(row.success.correct for row in rows)
        elapsed = median(row.elapsed for row in rows)
        print(f"  {label} prefill: {correct}/{len(rows)} correct;"
              f" median {elapsed:.2f}s")


if __name__ == "__main__":
    main()
