# Qwen3 thinking prefill: an A/B test

Call Me Maybe uses two separate generation stages. For function names, a
plain-text prompt ends in `Function name:` and a trie restricts what can follow.
For regex-substitution arguments, the [prompt builder](../src/prompt_encoding.py)
uses Qwen's chat format and asks for a JSON object. This experiment isolates that
second stage; it does not benchmark function-name selection.

## What changes in the prompt?

Both versions close the user message with `<|im_end|>` and open the assistant
turn with `<|im_start|>assistant`. In the non-thinking version, the prompt builder
also puts an empty, already closed thinking section **inside the assistant turn**.
The exact suffix is `"<think>\n\n</think>\n\n"`, as used by
[Qwen's chat template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json)
when `add_generation_prompt=True` and `enable_thinking=False`.

Generation starts at the end of the input in both cases. The prefill changes
what Qwen predicts next, not where generation starts or what the JSON validator
accepts. Putting those tags inside the user message would not prefill the
assistant's turn.

## What did the benchmark show?

The test used Qwen3-0.6B on a development Mac (CPU, float32) with the cached
model already loaded. The three
[bundled regex prompts](../data/input/function_calling_tests.json) were each
measured twice per variant after warm-up with alternating run order. Both
variants used the same SDK encoder, selected function, instructions, decoder,
and 128-token cap. Only the four-token suffix changed. Timing covers argument
prompt encoding and traced decoding through validation or failure; model loading,
function-name selection, and file writing are excluded.

| Metric | With empty block | Without empty block |
| --- | ---: | ---: |
| Correct substitution on the supplied input | 6/6 | 0/6 |
| Median argument-generation time | 8.21 s | 35.37 s to failure |
| Model calls per run | 31–40 | 128 |
| Rejected candidates per run | 1 | 13,043–15,377 |

| Prompt | With block: median time / rejects | Without block: median time / rejects |
| --- | ---: | ---: |
| Replace numbers | 9.77 s / 1 | 35.05 s / 14,848 |
| Replace vowels | 7.56 s / 1 | 35.05 s / 13,043 |
| Replace cat | 8.21 s / 1 | 36.36 s / 15,377 |

Correctness means the extracted source and replacement were exact, and applying
the generated regex produced the expected result on that example. It does not
prove the regex generalizes to other inputs.

## Why did it help?

- **With the block:** the top candidate was a Markdown fence (`73594`).
  The decoder rejected it and accepted an opening brace plus newline
  (`515`, rank 2).
- **Without the block:** the top candidate was `<think>` (`151667`). The
  JSON decoder rejected it. The first accepted candidate was whitespace,
  ranked between 13,041 and 15,373 depending on the prompt. Whitespace can
  be a legal prefix without completing a JSON object. Every run reached
  the generation cap without a complete object.

Testing a lower-ranked candidate does not call the model again: it uses the
same logits. The first model call took about 0.2 s in both variants. Most of the
extra time came from generating until the cap, not from making each model
call slower.

## Run it

From the repository root:

```sh
make benchmark-thinking
make benchmark-thinking THINKING_PROMPT=vowels
make benchmark-thinking THINKING_REPEATS=2 THINKING_WARMUP=1
```

The default is one measured pair per bundled regex prompt on CPU (float32),
without a separate warm-up. With a cached model, the default can take a
couple of minutes. Choose `numbers`, `vowels`, or `cat` for one pair, and
set `THINKING_DEVICE=auto` to let the SDK choose the device instead.
Optional warm-up runs both variants on the first selected prompt and excludes
those runs from the summary. Run order alternates across prompts and repeats.

The script changes only the exact empty-block suffix before SDK encoding and
runs the same production argument generator and trace in both variants. It
prints wall time, time spent calling SDK logits, input token count, model
calls, rejected candidates, the first proposed and accepted ranks, and
whether substituting on the supplied input produced the expected result.
The summary includes time to fail, not just successful runs. Hitting the
decoder's cap is a measured outcome, not a failing test. The benchmark
does not write output files and is not part of `make test`; the harness's
model-free regression tests are.

### Raw generation: watch the model continue to EOS

```bash
make benchmark-thinking THINKING_MODE=raw THINKING_PROMPT=vowels THINKING_MAX_TOKENS=192
```

This opt-in mode uses the same argument-generation prompt variants but
chooses the highest-logit token each step without the JSON validator. It
keeps going past a closing brace or `</think>`, stopping only when Qwen
generates an [EOS token](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json)
(`<|im_end|>` or `<|endoftext|>`) or hits the configurable raw token cap
(default: 192). A cap means the continuation is incomplete; it does not
imply the model would have stopped there.

Each arm reports the stop reason, time and generated count (including EOS),
followed by token IDs and piece previews. The trace omits the input prompt
and its prefill. The full continuation decodes output IDs jointly
and includes generated thinking markers but not EOS; isolated token previews
can show replacement characters when UTF-8 bytes span multiple tokens.
This is a greedy diagnostic, not Qwen's default sampled generation, and it
does not measure schema validity or rejection counts.

**Takeaway:** Use the prefill to make Qwen more likely to propose useful output;
keep the validator to enforce structure. The result is specific to these regex
prompts, model, and decoder. It does not show that disabling thinking is better
for unrelated tasks.
