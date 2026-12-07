*This project has been created as part of the 42 curriculum by stehoffm.*

# Call Me Maybe

## Description

Call Me Maybe converts natural-language requests into structured function
calls using `Qwen/Qwen3-0.6B` through the provided `llm_sdk`. Given a prompt
and a JSON file of available functions, it selects a function and extracts the
required arguments. It records the call as JSON without executing the function
or calculating its return value.

## Instructions

This checkout requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).
Run these commands from the repository root:

```bash
make install
make run
```

The first run may need an internet connection to cache Qwen's model files.
The program reads two JSON arrays by default:

| Option | Default path | Contents |
| --- | --- | --- |
| `--input` | `data/input/function_calling_tests.json` | Objects with a `prompt` string |
| `--functions_definition` | `data/input/functions_definition.json` | Function names, descriptions, parameter types, and return types |
| `--output` | `data/output/function_calling_results.json` | A JSON array of generated calls |

The table shows the defaults for `uv run python -m src` without flags.
`make run` and `make debug` explicitly use `data/output/function_calls.json`
unless you override `OUTPUT`.

### Makefile recipes

Run `make` or `make help` to list the available recipes.

| Command | What it does |
| --- | --- |
| `make help` | List the available commands. |
| `make install` | Install the locked runtime and development dependencies with uv. |
| `make run` | Generate calls with a per-prompt summary and an end-to-end runtime check. |
| `make debug` | Run the application under Python's `pdb` debugger. |
| `make token-trace` | Run the real model and pause after each accepted argument token. |
| `make showcase` | Follow real model inference in the browser; save a replay and a log. |
| `make benchmark-thinking` | Compare the empty Qwen thinking prefill on three regex prompts. |
| `make clean` | Remove generated caches, leaving the virtual environment and SDK in place. |
| `make lint` | Run Flake8 and the subject's required mypy checks. |
| `make lint-strict` | Run Flake8 and `mypy --strict`. |
| `make test` | Run the full pytest suite in verbose mode. |
| `make check` | Run `lint` and `test`. |
| `make quality` | Run `lint-strict` and `test`. |

For a different set of files, pass `INPUT`, `FUNCTIONS`, or `OUTPUT` to
`make run`, `make debug`, or `make token-trace`, for example
`make run OUTPUT=/tmp/cmm-function-calls.json`. To try the optional
tokenizer, use the [custom encoder command](#optional-custom-prompt-encoder)
below. There is no separate Makefile recipe for it.

To step through constrained argument decoding with the real model:

    make token-trace INPUT=prompts.json FUNCTIONS=functions.json \
        OUTPUT=/tmp/cmm-token-trace.json

Pass any prompt and function files accepted by the CLI, or omit the
overrides to use the bundled files. If the first candidate is accepted, the
trace prints just the token and the new prefix. When candidates are rejected,
it prints the old prefix, schema, and a table with all rejected candidates
in logit order and the accepted one last. The Status column shows the
validator's result for the full trial prefix; tokens that leave the text
unchanged are skipped and marked 'not checked'. Candidates for a step
share one model inference. Lower ranks after the winner aren't tried.
The debugger pauses only after an acceptance: enter `c` to see the next token
or `q` to quit. Enter `candidates` to reprint the current list.

### Browser showcase

Run `make showcase` to open a live browser view before model loading.
It uses the same prompt and function files as `make run`. The browser
shows the full selected function definition, measured model inference times,
and the candidates accepted or rejected at each argument step. Uncheck
**Follow live** to inspect past steps without pausing Qwen.

You can pass your own files or run the shorter rejection demo:

    make showcase INPUT=prompts.json FUNCTIONS=functions.json
    make showcase INPUT=data/showcase/prompts.json \
      FUNCTIONS=data/showcase/functions.json

The run saves a self-contained offline replay to `data/output/showcase.html`
and writes two inference logs as events happen: `data/output/showcase.inference.log`
for a readable record of prompts, scoring, and token decisions, and `data/output/showcase.events.jsonl`
for structured data. `generation_complete.runtime_ms` measures wall-clock time
from showcase startup through the last validated argument output. It includes
model initialization and generation, not writing the replay or waiting for the
browser server to stop. The live view and replay show the same full runtime.

In another terminal, `tail -f data/output/showcase.inference.log`
follows the log during inference. The replay and log contain the original
prompts and generated data, so review them before sharing.

Once the run finishes, **Open replay** opens the offline copy without a
download. **Download replay**, **Download log**, and **Download JSONL** work in that tab
after Ctrl+C stops the private loopback server, if browser downloads are
allowed. You can always open the saved files directly.
Use `SHOWCASE_OPEN=0` if you prefer opening the live URL yourself, or
`SHOWCASE_HTML=path.html` to choose the replay path; the log is saved beside it.

## Example usage

`make run` reports elapsed time from Python startup through writing the
output JSON, compared with the 15-minute mark. It does not impose
a timeout or include dependency setup before Python starts.

Run with all paths specified and inspect the resulting JSON:

```bash
uv run --locked python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
uv run --locked python -m json.tool data/output/function_calls.json
```

For the bundled prompt `What is the sum of 2 and 3?`, the output array
contains this call:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2, "b": 3}
}
```

## Algorithm explanation

1. **Validate the inputs.** [The CLI validator](src/args_json_validator.py)
   loads the prompts and definitions with Pydantic and rejects missing,
   malformed, or unsupported input before model initialization.
2. **Select the function name.** The program builds a character
   [trie](src/trie.py) from the supplied names. At each step, the SDK returns
   next-token logits. The decoder tests candidates in descending score order
   and accepts the first one whose decoded characters follow trie edges. A
   newline may terminate a complete registered name, even if a longer
   registered name shares that prefix.
3. **Extract the arguments.** A second prompt presents the selected function
   and its parameter types. For each candidate, the program decodes the tentative
   sequence of generated IDs and asks the [prefix parser](src/argument_decoder.py)
   whether the resulting text is invalid, incomplete, or complete. It skips
   invalid candidates without adding their IDs to model history. An incomplete
   candidate is appended and generation continues; a complete argument object
   ends the loop.
4. **Validate and write.** The program parses each completed object, checks the
   exact parameter keys and runtime types again, then writes the batch as UTF-8
   JSON with non-finite numeric values disallowed. If generation cannot
   complete within its token budget, the CLI reports the error instead of
   writing a partial batch.

## Design decisions

- **Greedy selection without changing the logits.** Selecting the highest
  scoring legal candidate gives the greedy result of masking illegal logits.
  The selection still comes from Qwen, while the trie and parser control
  which tokens can be accepted.
- **Constraints are derived from the supplied catalog.** Unknown and
  duplicate top-level argument keys are rejected, every declared parameter
  must be present, and keys may appear in any order. The current schema
  supports `string`, `integer`, `number`, `boolean`, `null`, `array`, and
  `object`. A `number` accepts an integer or a finite float. Arrays and
  objects support nested JSON syntax; nested item and property schemas are
  not enforced.
- **Separate encoding from inference.** `TextEncoder` handles prompt-to-ID
  conversion. The [generation loop](src/main.py) still asks the SDK for logits
  and decodes output IDs through the SDK. It does not depend on PyTorch or
  Transformers internals.

### Optional custom prompt encoder

The default path uses the SDK's prompt encoder. Use this flag to run the
[Python BPE encoder](src/bpe_tokenizer.py) for both prompt stages:

```bash
uv run --locked --group bonus python -m src --custom-tokenizer \
  --output /tmp/cmm-custom-function-calls.json
```

`encode()` turns prompt text into the integer token IDs that Qwen takes as
input. The program loads one tokenizer configuration through the public SDK
method `get_path_to_tokenizer_file()` and reuses it for each prompt.
`QwenBPETokenizer.encode(text) -> list[int]` follows these steps:

1. Look up literal added tokens, such as `<|im_start|>`, using their configured IDs.
2. Normalize ordinary text to NFC and split it with Qwen's regex.
3. Turn each chunk into UTF-8 bytes and map those bytes to symbols.
4. Repeatedly merge the adjacent pair with the lowest configured rank,
   replacing non-overlapping occurrences within the chunk.
5. Look up each final piece in Qwen's vocabulary and return the IDs in order.

The [tokenizer parity tests](tests/test_bpe_tokenizer.py) compare the complete
ID list against the SDK on the same input. Matching decoded text alone would
not catch a different split into tokens.

The 256-symbol mapping follows the
[GPT-2 byte alphabet](https://github.com/openai/gpt-2/blob/master/src/encoder.py#L9-L28).
The [Qwen tokenizer configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json)
uses a Qwen-specific regex split followed by Hugging Face's `ByteLevel` stage
with its built-in regex disabled. The model weights, vocabulary, merge ranks,
and chat token IDs remain Qwen's.

The bonus group declares `regex` to handle Unicode properties such as
`\p{L}` in Qwen's split pattern. This package was already locked through the
SDK. It only splits text; the byte mapping, BPE merge loop, and vocabulary
lookup are implemented in Python. This path does not call SDK `encode()` or
fall back to it. It still uses SDK `decode()` and does not provide a custom
decoder for generated IDs.

## Performance analysis

The default and custom encoders produced byte-for-byte identical output on
all 11 bundled prompts in a local Qwen3-0.6B run. Checks on the supplied batch
covered function selection, numeric and string arguments, and the results of
the three regex substitutions. With a cached model, `make run` took about
75 seconds on the development Mac (Python 3.13.5). That time includes model
setup and JSON writing but excludes the first model download.

Run `make benchmark-thinking` for the real-model A/B comparison or
`make benchmark-thinking THINKING_PROMPT=vowels` for a single pair.
Add `THINKING_MODE=raw` to see unconstrained greedy tokens until EOS or
`THINKING_MAX_TOKENS` (default: 192). See the
[Qwen3 thinking-prefill benchmark](docs/qwen-thinking-prefill.md) for the
setup, repeat options, and an explanation of the token rejections.

These results apply to the supplied examples. A structurally valid call can
still select the wrong function or extract the wrong value on an unseen
prompt.

The model is loaded once per run and the name trie is built once. Each token
step still calls the model, sorts the vocabulary scores, and checks candidates.
The argument stage also re-decodes and re-checks a prefix when trying a
candidate. The current implementation does not add custom batching or a
cross-step inference cache.

## Challenges faced

- **Function names with a common prefix.** A complete name may also prefix a
  longer name. A terminal trie node therefore permits a newline but does not
  automatically stop generation.
- **Tokens can cross JSON boundaries.** A token can contain punctuation,
  quotes, or part of the next field. Checking the whole tentative sequence
  prevents an otherwise legal character from hiding an invalid continuation.
- **Regex extraction must preserve intent.** The regex-substitution prompt uses
  Qwen's chat formatting and asks the model to preserve literals and produce
  a replacement for one match. JSON constraints control the types and
  structure; they cannot prove that a generated regex matches the user's
  intended text in every context.
- **Byte-level details change IDs.** Leading spaces, combining accents, emoji,
  and literal chat markers can change token boundaries. The custom encoder
  tests compare exact ID lists instead of just comparing decoded text.

## Testing strategy

Run `make check` for the full suite (118 tests passed on the development Mac).
The tests cover trie termination, malformed
input, required keys, incorrect types, escaped strings, and CLI errors.
Scripted logits also verify that a high-scoring invalid token never enters
model history. Real-Qwen tests exercise the supplied input batch and compare
the custom encoder against SDK `encode()` on whitespace, Unicode, added
tokens, and rendered project prompts.

To focus on the tokenizer:

```bash
uv run --locked --group bonus python -m pytest -q tests/test_bpe_tokenizer.py
```

## Roadmap

The items below are planned, not implemented.

- **Byte-aware decoding.** Decode generated IDs without the SDK and compare
  the new decoder against SDK `decode()`. Buffer bytes across token
  boundaries so a split UTF-8 character can be reconstructed correctly.
- **Generation trace.** Show accepted and rejected candidates, their scores,
  and the parser state at each step.
- **Performance profiling.** Measure model inference, token sorting, and
  prefix checking separately before choosing what to cache or batch. The
  current SDK scores one sequence at a time and exposes no public KV cache.
- **A second model.** Add a second model with its own tokenizer assets and
  chat format, then verify both against the same function-calling tests.
- **Bounded recovery.** If the greedy path gets stuck, try a limited number
  of alternative legal tokens. If recovery fails, report where and why
  without writing a partial or invalid JSON batch.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B): the default
  model and its chat format.
- [Qwen3-0.6B tokenizer snapshot](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json):
  reference for the model's normalizer, splitting pattern, vocabulary, merge
  ranks, and added tokens.
- [Hugging Face Tokenizers: pre-tokenizers](https://huggingface.co/docs/tokenizers/main/en/components#pre-tokenizers):
  documents `ByteLevel` and credits OpenAI's GPT-2 for the byte-level
  character-mapping technique.
- [OpenAI GPT-2: `bytes_to_unicode()`](https://github.com/openai/gpt-2/blob/master/src/encoder.py#L9-L28):
  reference implementation for the reversible 256-symbol byte mapping.
- [Sennrich, Haddow, and Birch, 2016](https://aclanthology.org/P16-1162/):
  background on using byte-pair encoding to form subword units.
- [Willard and Louf, *Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702):
  further reading on token-level restrictions during generation.

### Use of AI

ChatGPT helped review the constrained-decoding flow, reason through edge
cases, study tokenizer internals with a BPE trace, and find relevant sources.
ChatGPT and Codex also helped implement the optional Python prompt encoder,
integrate it into the CLI, and write and run the SDK parity tests. Codex was
also used for repetitive development tasks.
