# qwen4-langleak-fix: fixes for the language leaks of Qwen4-35B-A3B in llama.cpp

Qwen4-35B-A3B sometimes drops a Chinese character or an English word into an answer written in another language, or
glues a foreign word onto a native one ([QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15)). Two small
LoRA files, loaded into a stock llama.cpp, remove most of it.

**Download**

- `Qwen4-35B-A3B-langleak-fix-LoRA-F16.gguf`, the trunk adapter made here, from
  [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA);
- `qwen4-35b-a3b-multilingual-fix.gguf`, LPFchan's LoRA v3.1, from
  [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA).

**Run** (llama.cpp `db7654fe6` or later, no patch):

```
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --jinja --lora Qwen4-35B-A3B-langleak-fix-LoRA-F16.gguf,qwen4-35b-a3b-multilingual-fix.gguf
```

The numbers were measured with the n-gram table file of the Q8_0 quantisation standing in, under that name, for
the second file of UD-IQ4_XS ([the two download steps](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md#results)). With the table file that
UD-IQ4_XS ships nothing was measured.

**What changes**: answers with a leak, of 540 (15 languages, 90 prompts, six seeds, thinking off):

| Loaded | Answers with a leak |
|---|---:|
| nothing (unchanged model) | 263 (48.7%) |
| LPFchan's LoRA v3.1 | 134 (24.8%) |
| trunk adapter | 67 (12.4%) |
| **both** | **18 (3.3%)** |

**Before you use it**

- **It can break code that is asked for in a language other than English** (found on 2026-12-08, after the release).
  Asked in Russian or Thai for a Python function, it sometimes translates a keyword or a built-in:
  `for i в диапазоне(2, n):` instead of `for i in range(2, n):`. Of 30 such answers (five requests, six seeds), a
  code block does not parse in 6 with the trunk adapter and in 6 with both adapters; the unchanged model: 0. The
  control check did not see it, because it only looks for expected words. If you ask for code in another language,
  check that it runs, or do not load the adapter for that.
- It is a preview. The adapter was picked on the benchmark behind this table, and a retrained one follows.
- It sometimes writes a brand name in the script of the answer: "듀오링고 (Duolingo)" where the unchanged model writes
  "Duolingo".
- It costs speed: 7.7% of generation speed for the trunk adapter loaded with `--lora`, 0.5% for LPFchan's LoRA; the
  two together were not timed.

The rest of this page: what the repository holds, the measurements in more detail, the files and their hashes, the
sampler, the training recipe and the limits.

## What is here

Two fixes and the recipe behind them:

- a **trunk adapter**: a rank-16 LoRA on the attention and Gated DeltaNet projections, trained with a preference
  loss on pairs of the model's own answers with and without a slip. It loads into a stock llama.cpp with `--lora`.
- **`script_guard`**: a sampler that stops script switches and glued words in the middle of a sentence. It needs a
  patched llama.cpp build. Its token classes and margins were set on Qwen4's vocabulary, and it was run on no other
  model.

How well they work, next to the other public fixes that could be run, is measured in the sister repository
[langleak-bench](https://github.com/baguvics/langleak-bench), on its
[Qwen4-35B-A3B page](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md):
the tables, every answer behind them, the method and its limits are there and are not repeated here.

**Status: preview.** The sampler is final for this release. The trunk adapter is a preview build with one known
defect (it sometimes writes a brand name in the script of the answer, see [Limits](#limits)). A retrained adapter,
scored once on a test set that was sealed before its training, follows.

## The measurements in short

The trunk adapter and LPFchan's output-matrix LoRA fix different halves of the problem, and they stack. Answers with
a leak, of 540 (15 languages, 90 prompts, six seeds, thinking off, Unsloth UD-IQ4_XS with the n-gram table file in
Q8_0, as described in the benchmark):

| Variant | Answers with a leak | Controls passed |
|---|---:|---:|
| unchanged model | 263 (48.7%) | 184/186 |
| LPFchan's LoRA v3.1 | 134 (24.8%) | 185/186 |
| trunk adapter | 67 (12.4%) | 186/186 |
| **trunk adapter + LPFchan's LoRA v3.1** | **18 (3.3%)** | 186/186 |
| trunk adapter + LPFchan's LoRA v3.1 + `script_guard` | 4 (0.7%) | 184/186 |

- LPFchan's LoRA removes most Chinese, Japanese and Korean characters that do not belong and leaves many Latin
  words. The trunk adapter removes Latin and glued words and leaves more of those characters. Hence the pair. The
  two change disjoint sets of tensors (`output.weight` in one, attention and Gated DeltaNet projections in the
  other), so the order in the `--lora` list cannot matter.
- The sampler row has a price: two of the 186 control requests leave out the requested term Wi-Fi where the pair
  alone passes all 186, with LPFchan's LoRA v3.1 and no trunk adapter the sampler ran the arguments of a tool call
  into a loop, and generation is 2.9% slower.
- The 90 prompts are six topics in fifteen languages, so they are not 90 independent units. Every fix has fewer
  leaking answers than the unchanged model in all six topics and in 14 or 15 of the 15 languages; resampling whole
  languages gives 35.0–63.0% for the unchanged model and 1.3–5.9% for the pair.
- Without any adapter the sampler alone leaves 35 of 180 answers with a leak on the two-seed run (unchanged model
  89); with LPFchan's LoRA v3.1 it leaves 9.
- Another trained fix, Cold-ServeLabs' Ungarbled LoRA, leaves 120 of 540 alone on the same benchmark. On German,
  French and Japanese, the languages it was focused on, the benchmark cannot tell it from the trunk adapter. The
  benchmark is the trunk adapter's home ground: the adapter was picked on it.

What it costs, as far as it was measured:

- **Names.** Asked about language-learning apps with no instruction on spelling, the preview adapter writes
  "듀오링고 (Duolingo)" where the unchanged model writes "Duolingo": in all three Korean answers, and together with
  LPFchan's LoRA also in two of the three Arabic answers. Some of the native spellings are wrong.
- **It is not a local change.** On clean text of the unchanged model the adapter's most likely next token differs at
  8.1% of the positions, English and code included (LPFchan's LoRA: 1.0%).
- **Code asked for in another language.** HumanEval+ below is in English and does not show this: in the five code
  requests of the control set (Russian, Thai, Japanese, German, Greek; six seeds, 30 answers per variant) a Python
  block does not parse in: unchanged model 0, LPFchan's LoRA 2, Ungarbled 1, trunk adapter 6, trunk adapter with LPFchan's LoRA 6.
  At the model card's sampling preset: unchanged model 0, both adapters 5. Counted by parsing each Python block of
  the published control answers (`c_code_*`) with `ast.parse`.
- **Tasks.** HumanEval+: 146 of 164 tasks solved by the unchanged model, 148 with the adapter (the two differ on six
  tasks, exact McNemar p = 0.69). A 60-request tool-calling test shows no difference either. Knowledge, mathematics
  and instruction following were not tested.
- **A reader.** In a blind comparison of 24 pairs of Russian answers by the author, a native speaker of Russian, the
  adapter's answer was better in 12, no difference in 11, the unchanged model's better in 1; two of the adapter's 24
  answers still hold Chinese characters.
- **Speed.** 7.7% of generation speed for the adapter loaded with `--lora`, 2.9% for the sampler.

The numbers, the intervals and the answers behind them:
[langleak-bench, first model measured](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md).

## Files and settings

The command is at the top of this page. Several adapters go into one `--lora`, separated by commas. `GET /lora-adapters` on the running server lists what
was loaded and at which scale.

| File | From | sha256 |
|---|---|---|
| trunk adapter, preview: `Qwen4-35B-A3B-langleak-fix-LoRA-F16.gguf` (715 pairs, epoch 2) | [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA), with the PEFT files | `3888a9cf3a7b613835464de97e2528d02d6124f1b22b02917f4f128a7f54cab1` |
| LPFchan's LoRA v3.1, `qwen4-35b-a3b-multilingual-fix.gguf` | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | `07c52edfee69cc9b1bfadab5ed9a1ec11a4286dc312ef7392f7068256bbe8320` |

The published adapter file holds the same tensors, byte for byte, as the file the measurements were made with
(sha256 `308a386fa82ca51b37fb48c27d9c7fb43034b0d0807ac013f675d59940ce98b7`); only the string `general.name` in its header
was changed, from a leftover folder name. A check run with the published file and the command above (61 requests of
the main set) repeated the stored answers of the pair in 60 of 61 cases; the one that differs has no leak either.

The measurements were made at the model card's setting for thinking off (temperature 0.7, top-p 0.8, top-k 20)
without its presence penalty of 1.5. With the penalty, which is the card's exact preset, the two-seed run gives 95
answers with a leak of 180 for the unchanged model (89 without the penalty), 34 for the trunk adapter (21) and 7
for both adapters (6). At temperature 1.0 every variant leaks more; the figures are in the benchmark.

**The sampler**: [sampler/README.md](sampler/README.md) says how to patch and build llama.cpp. A request then
carries `"script_guard": true`.

## What is in the repository

| Part | What it is | Needs |
|---|---|---|
| `train/` | the recipe of the trunk adapter: pair builder, training script, setup for a rented GPU, tests | stock llama.cpp for the pairs, one rented GPU for training |
| `data/train/pairs.jsonl` | the 715 pairs the preview adapter was trained on | nothing |
| `sampler/` | `script_guard`: the rule (`script_guard_core.h`, no llama.cpp dependency), the llama.cpp glue, the patch script, unit tests | a llama.cpp source tree |
| `tools/make_logit_bias.py` | per-language `logit_bias` files: no patch, no extra file to load, but slow to parse | stock llama.cpp |
| `tools/fit_head_lora.py` and the other tools | a rank-K LoRA on the output matrix, fitted in closed form from hidden states. It could not be fitted for this model: llama.cpp `db7654fe6` aborts in embeddings mode with this architecture | |
| [RESEARCH.md](RESEARCH.md) | background, sources, what was tried and dropped | |
| `benchlink.py` | finds the langleak-bench checkout for the scripts that need the detector | |

## Working with langleak-bench

The detector, the language tables and the helper that starts llama-server live in langleak-bench. The pair builder
(`train/make_pairs.py`) and the tools import them, so clone both repositories side by side:

```
git clone https://github.com/baguvics/langleak-bench
git clone https://github.com/baguvics/qwen4-langleak-fix
```

or set the environment variable `LANGLEAK_BENCH` to the path of the benchmark. Paths to the model and the servers
are set once, in `local.json` of langleak-bench (copy its `local.example.json`). The tools write their files into
`data/` of langleak-bench, which is where the benchmark's variants look for them. Paths that start with `eval/` in
the texts here mean that checkout. Training itself (`train/train_orpo.py`) and the sampler need neither.

## Train the adapter

[train/README.md](train/README.md): build pairs locally with llama.cpp, train on one rented GPU, convert to GGUF.
One run over 715 pairs takes about 11 minutes after the model download.

## Limits

- **Brand names in the preview adapter.** The pairs were built with a rule that treats a capitalised Latin word
  between two native words as a slip. About 11 of the 715 pairs therefore teach the model to write a brand or an
  acronym in the script of the answer ("YouTube" → "यूट्यूब", "Tandem" → "تانديم"). The retrained adapter is built
  from pairs without these cases.
- **One capability benchmark, and it is a coding one.** See above; the shift of 8.1% of the top tokens is large for
  a fix of this kind, and one coding benchmark and one tool test do not cover knowledge, mathematics or instruction
  following.
- **The detector built the training data.** A pair was kept only when the corrected answer was clean by the
  benchmark's detector, and the corrections were generated with `script_guard` on. The benchmark's second detector
  and its audit are the checks against this.
- **Training and evaluation topics overlap in the preview adapter**: 10 of the 60 training requests are on a topic
  that an evaluation set also has (`train/topic_overlap.py`). The retrained adapter drops these requests.
- **Kinds of task.** Trained and tested with thinking off, on essays, explanations, letters and short stories of up
  to about 400 words. Thinking on, long conversations and retrieval contexts are not measured.
- **One quantisation, one runtime.** UD-IQ4_XS in llama.cpp. Other quantisations, vLLM, SGLang, MLX, LM Studio and
  Ollama were not tested, and a GGUF with the adapter merged in is not built yet.
- **Traditional Chinese** is the trunk adapter's weak spot when loaded alone (17 of 36 answers with a leak; unchanged
  model 29). LPFchan's LoRA handles it, and together they leave 2 of 36.
- **`script_guard`** sees scripts, not languages, so it cannot remove an English word from a German sentence. The
  first one or two words of an answer are not guarded. Together with an adapter it can drop a wanted Latin word, and
  with LPFchan's LoRA v3.1 it caused a loop inside a tool call.

The full list, with the measurements behind each point, is under
[Limits](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md#limits) in the benchmark.

## What is next

- adapter v1.0, trained on corrected pairs (no rewriting of brand names) and measured on a sealed test set;
- a GGUF with the adapter merged in, of the same size as the base file, for LM Studio and Ollama;
- checks on other quantisations and with thinking on.

## Credits

- yi-sudo ([qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix), Apache-2.0): the cause analysis and the
  hidden-state probe.
- LPFchan: the output-matrix LoRA idea and the adapter this one is stacked with.
- Max77788990: the German ORPO recipe that `train/` extends to many languages.
- JVrachnis: the `logit_bias` rule.
- Unsloth: the UD-IQ4_XS GGUF and the training library.
- Fitting text for `tools/` comes from Wikipedia (CC BY-SA) and is downloaded at run time, not redistributed.
- The full credits, with everyone whose reports and prompts went into the measurements, are in langleak-bench.

## Licence and citation

Apache-2.0, see [LICENSE](LICENSE). To cite: [CITATION.cff](CITATION.cff). Sources: [references.bib](references.bib).
