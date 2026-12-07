# script_guard: a context-aware sampler against mid-sentence script switches

`script_guard_core.h` holds the whole rule and has no llama.cpp dependency. `script-guard.inc` is the llama.cpp glue,
`apply_patch.py` inserts it into a llama.cpp source tree, `test_script_guard.cpp` holds the unit tests and a CPU
micro-benchmark.

## What it does

At every step it looks at the text generated so far and removes tokens that would switch the script in the middle of a
sentence, unless the model is clearly confident about the switch.

- The dominant script is taken from the last ~100 characters of the current segment. A control token (turn start, end
  of reasoning, tool call) starts a new segment, so the language of the prompt or of the reasoning never constrains the
  answer. The rest of the line after a control token (at most 24 bytes) is ignored, so the role word of a chat
  template (`assistant`, `model`) does not count as text. Nothing happens inside ``` code blocks, or until one script clearly dominates (at least 8 letters and twice
  as many as all other scripts together).
- Tokens of the dominant script, digits, punctuation and anything that continues a run already in progress are never
  touched. Once a foreign word or a requested translation has started, it can go on.
- A token that switches to another non-Latin script is removed unless the text is inside brackets, quotes or inline
  code, or the token beats every allowed token by `script_guard_foreign_margin` logits (default 4.0).
- In text whose dominant script is not Latin, a Latin word right after a native word is gated the same way with
  `script_guard_margin` (default 2.5); it always passes at the start of a line and inside brackets, quotes or code.
- A Latin piece glued to a native word, a native ending glued to a Latin word, and a piece that mixes both are removed
  outright for scripts that separate words with spaces (Cyrillic, Greek, Armenian, Hebrew, Arabic, Indic, Georgian).
  Thai, Japanese, Chinese and Korean attach Latin words without a space, so there glue is gated by the margin instead.

It is not tied to one model: the rule only needs the token pieces of the vocabulary.

## Cost

Measured with `eval/bench_speed.py` on an RTX 5070 Ti with speculative decoding on: 2.9% of generation speed (median
of 24 paired answers, sampler off and on alternating inside one server process, 114.2 → 111.6 tok/s). The sampler is
called about once per generated token and takes 0.22 ms on average.

It makes one pass over the logits and keeps only the entries within `depth + slack` (8 + 4) logits of the maximum;
only those are looked up in the token-class table (72 classes for this vocabulary, computed once and shared between
sampler clones). Tokens more than `depth` below the best allowed token are never touched, because no sampler picks
them. A second pass happens only when the best allowed token is more than `slack` below the top, which was 53 of
6,046 active calls in a test run.

## What it cannot do

- It sees scripts, not languages: an English word in German text, Simplified characters in Traditional Chinese text
  and Chinese-only characters in Japanese text all pass.
- The first one or two words of a segment are not guarded (no dominant script yet).
- A wrong but confident switch passes the margin. Lower margins catch more slips and block more legitimate names.

## Build

Use a copy or a fresh clone of llama.cpp, not a tree you build other things from.

```
python -X utf8 sampler/apply_patch.py /path/to/llama.cpp --check   # are the anchors still there?
python -X utf8 sampler/apply_patch.py /path/to/llama.cpp           # patch (keeps .orig copies)
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build -DCMAKE_BUILD_TYPE=Release   # plus your backend flags
cmake --build /path/to/llama.cpp/build --config Release --target llama-server
```

The patch was checked against llama.cpp commit `db7654fe6`. If upstream moves the anchors, `--check` says which one.

## Use

Per request, next to the usual sampling fields:

```json
{"script_guard": true, "script_guard_margin": 2.5, "script_guard_foreign_margin": 4.0}
```

## Tests

```
g++ -O2 -std=c++17 sampler/test_script_guard.cpp -o test_script_guard     # or: cl /O2 /EHsc /std:c++17 /utf-8 ...
python -X utf8 tools/dump_vocab.py                                         # optional: real token pieces for the benchmark
./test_script_guard data/vocab.bin
```
