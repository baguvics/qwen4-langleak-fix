# qwen4-langleak-fix: fixes for the language leaks of Qwen4-35B-A3B in llama.cpp

Qwen4-35B-A3B sometimes puts Chinese characters or English words into an answer written in another language
([QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15)). A German answer of the unchanged model:

> Die Atmosphäre enthält viele kleine Moleküle,主要是 Stickstoff und Sauerstoff.

A small adapter file, loaded into an unpatched llama.cpp, removes most of it; together with LPFchan's LoRA even more.

> **Status, 2026-12-11: this project is finished.** I also maintain [langleak-bench](https://github.com/baguvics/langleak-bench),
> the benchmark that compares fixes for these leaks, and ranking my own fixes on my own benchmark is a conflict of
> interest that disclosure does not remove. This last release adds an optional output-matrix file (the "head", below)
> and the tool that made it. After it I make no new adapters or heads. The adapter and the head stay available as they
> are; I still answer issues here, and the work goes into the benchmark. Anyone is welcome to build on the tool: the benchmark will measure your fix the same way
> as any other.

Every leak count here is measured with [langleak-bench](https://github.com/baguvics/langleak-bench)
(DOI [10.5281/zenodo.25027455](https://doi.org/10.5281/zenodo.25027455)), a benchmark by the same author. How Qwen4 compares
with other models, and this fix with the other public ones: the [leaderboard](https://baguvics.github.io/langleak-bench/).

**Part of langleak:** [benchmark](https://github.com/baguvics/langleak-bench) ·
[`uvx langleak-bench`](https://pypi.org/project/langleak-bench/) ·
[leaderboard](https://baguvics.github.io/langleak-bench/) ·
[adapter](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA) ·
[merged GGUF](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-GGUF)

## Quick start

1. Download `Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf` (44 MB), the adapter made here:
   [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA)
2. Start llama.cpp (build 13015, commit `db7654fe6`, or later; the first release with downloads is b13016; no patch) with it:
   ```
   llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --jinja --lora Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf
   ```
3. Check: `GET /lora-adapters` on the running server lists the file at scale 1.0.
4. Optional: add LPFchan's LoRA (`qwen4-35b-a3b-multilingual-fix.gguf` from
   [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA))
   after a comma: `--lora Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf,qwen4-35b-a3b-multilingual-fix.gguf`.
   The two touch different weights and stack; the pair leaks least in the table below.

Answers with a leak (15 languages, thinking off, langleak-bench 0.1.0). The sealed test set is 90 prompts that no
fix was tuned on, three seeds, scored once; the main set is 90 other prompts, six seeds:

| Loaded | Sealed test set, of 270 | Main set, of 540 |
|---|---:|---:|
| nothing (unchanged model) | 123 (45.6%) | 263 (48.7%) |
| LPFchan's LoRA alone | 68 (25.2%) | 134 (24.8%) |
| this adapter alone | 34 (12.6%) | 75 (13.9%) |
| **both** | **18 (6.7%)** | **21 (3.9%)** |

These numbers were made with LPFchan's LoRA v3.1, with a download of the model from 2026-12-04 and with the n-gram
table file of the Q8_0 quantisation instead of the one UD-IQ4_XS ships. A download today gives LPFchan's v3.2,
which measures the same on the main set. [What exactly was measured](#files-and-settings)

**Tested:** llama.cpp, one quantisation (Unsloth UD-IQ4_XS), text prompts, 15 languages, thinking off. The merged build was measured in llama.cpp and Strata.
**Not tested:** LM Studio, Ollama, vLLM, MLX, other quantisations, prompts with images. For programs without
`--lora` there is a [merged build and a merge script](#without-lora-support-a-merged-file).
Mac: a community MLX build exists, not measured here ([link and remarks](#files-and-settings)).

**Before you rely on it:** leaks become rare, not zero · code asked for in another language can still break, so
run it · Korean answers of the pair may respell names · generation is several percent slower · if the pair is
worse on your case, load this adapter alone. [Known defects](#known-defects) · [All limits](#limits)

## The head: an output-matrix file for 12 languages

Download `qwen4-35b-a3b-langleak-head-1.0-F16.gguf` (5.5 MB, sha256 `caf00427d7c14ef8bb9a954cfe688810832e819df5c31004032af732c03df507`) from the `head/` folder of [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA).

An optional second file, loaded together with the adapter. It edits only the output matrix (`output.weight`) of the
model: a rank-11 LoRA with one column per group of languages. Each column has a detector that reads which language is
being written, and a set of tokens it lowers while that language is written: Latin word pieces, more for pieces glued
to a word, and Chinese characters in languages without them. It does not lower the letters of any other script.
It also has a Japanese column (lowers Latin pieces and Han forms that are not Japanese) and a Chinese column (raises
Han characters, lowers Latin a little); the file cannot be switched off per language, so it acts in Japanese and
Chinese answers too.

**For 12 languages:** Russian, Ukrainian, German, French, Spanish, Hungarian, Greek, Arabic, Hebrew, Hindi, Thai,
Korean. **Not for Japanese or Chinese.**

Load it after the adapter, separated by a comma (two `--lora` flags also work: llama.cpp prints a warning that
only the last is used, but both are loaded). The head was measured only together with the adapter, never alone on
the unchanged model:
```
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --jinja --lora Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf,qwen4-35b-a3b-langleak-head-1.0-F16.gguf
```

**Result on a held-back set.** 90 prompts in 15 languages written for this test, plus the 36 control prompts of the
second held-back set, which were already seen during development; the sha256 of the file was
published before the run ([commit 9e0bfc6](https://github.com/baguvics/langleak-bench/commit/9e0bfc621c26304cae5415928a10f304bccd3b38));
two seeds; scored once with langleak-bench 0.3.2 (column "+ foreign words"); the prompts and every answer are published ([folder](https://github.com/baguvics/langleak-bench/tree/main/results/qwen4-35b-a3b/sealed3)).

| | adapter alone | adapter + head |
|---|---:|---:|
| answers with a foreign word, the 12 languages | 18 of 144 | **3 of 144** |
| answers that got better / worse | | 15 / 0 (sign test p = 0.0001) |
| controls passed, the 12 languages | 45 of 53 | 47 of 54 |
| names asked in the name controls, kept in Latin letters | 14 of 14 controls | 14 of 14 controls |

The control rows are a check that nothing broke, on controls seen before; only the 90 prompts were new.

The run had four arms; this page reports the two that concern this file. All four answer files are in
langleak-bench ([folder](https://github.com/baguvics/langleak-bench/tree/main/results/qwen4-35b-a3b/sealed3)). Fixes are compared with each other on the
[leaderboard](https://baguvics.github.io/langleak-bench/), not here.

- No language got worse.
- The gain is in the languages not written in Latin script: Russian, Ukrainian, Greek, Arabic, Hindi, Thai and Korean.
- In German, French, Spanish, Hungarian and Hebrew the adapter had no flagged answer on this set, and the head
  changed nothing there.
- English content words in Latin-script text are not counted by the benchmark (see its issue #1). Counted separately with a frequency-list rule:
  - on this set, German 0 → 1 and the others 0;
  - on the earlier sets, Hungarian answers with an English word went from 1 to 3 of 36 and French from 0 to 2 of 36;
  - a head with random weights gave 3 of 36 in Hungarian.

  The head is not claimed to help in these four languages.
- **Japanese and Chinese:** not designed for them. On this set they changed by: Japanese 1 → 0, Chinese 0 → 0, Traditional Chinese 5 → 3 of 12 answers each. For these languages, use the adapter alone.

**How the scope was chosen.** The head was first built and judged for all 15 languages and fell short in Japanese
and Chinese on the development set and two earlier held-back sets (540 answers; "the earlier sets" below). The scope
was narrowed to 12 languages on 2026-12-11, after those sets had been read and before the held-back set was run.
Their numbers are therefore not given as test results.

**Costs and limits, seen on the earlier sets:**
- one answer in 540 ran away into one repeated token, in Japanese. The head lowers native kanji at some states, and a
  token it leaves alone took their place;
- names the answer adds on its own (not the ones asked for) can move to the native script, for example a brand written in Hangul or Arabic letters;
- English glosses in brackets can be dropped;
- brand names that are also common English words (Apple, Edge, Opera, Signal, Teams) are in the lowered tier; no asked
  name was lost on the held-back set (14 of 14 name controls), but such names can be written less often;
- a replaced word can change meaning slightly (on the held-back set: "energy" became the Arabic word for "gas" in one answer);
- one set, two seeds, one quantisation (UD-IQ4_XS), one sampler setting, one detector version, 144 answers in scope.

**The tool.** `tools/fit_head_lora.py` builds such a file on the CPU in minutes from hidden states captured once on
the GPU with `tools/capture_hidden.py` (a stock llama.cpp build stops with "tensor read out of bounds" on this model in embeddings
mode; `tools/llama-embd-rows.patch`, a 12-line change to `src/llama-context.cpp` made on commit `db7654fe6` of ggml-org/llama.cpp, makes it
work); `tools/groups_latinhan.json` is the
configuration of this release; `tools/gate_head.py` prints, before any GPU run, how much each class of tokens moves in
each language, as means and as the share of positions moved by more than 1. Run on the unshipped profiles it prints their fault on the CPU (for the first general head: 44% to 81% of
each language's own written letters lowered by more than 1). Run on the shipped head it also prints GATE FAIL:
kanji and Han lowered by more than 1 at 14% of the written positions in Japanese, 23% in Chinese and 9% in
Traditional Chinese (limit 5%), and glued Latin pieces at -0.31 to -0.50 in German, French and Spanish
(limit 0.3). The head was released with these for the 12 languages; they are the costs listed above and the
reason Japanese and Chinese are out of scope. The share column was added after the runaway answer: means
alone had not shown it. `gate_head.py` needs the `gguf` package. `tools/experiments/` holds the configurations that were tried and not shipped, one line each.

What we learned, for anyone building on it:
1. **Do not lower another script's letters in a multi-column head.** Every column then lowers every other language's
   own text by the sum of the other detectors' readings. In our first general head this made a capitalised English
   word cheaper than Cyrillic, and Russian answers got worse.
2. **Check the shift per token class per language before you run anything.** The detectors' calibration report
   alone did not show it.
3. **A frequency list can tell a common English word from a name ("Museum" from "Samsung"); a token tier cannot.
   Neither can tell "Museum" from "Apple".**
4. **Han penalties add up across columns.** At states where a non-Han detector reads high, the native kanji of
   Japanese text are lowered. This caused the one runaway answer, and it is one of the reasons Japanese and Chinese are
   out of scope (the other: Simplified forms in Traditional Chinese answers on the earlier sets).
5. **Judge with a rule written before the run, on prompts nobody has seen, once.** Two earlier heads (a Russian one
   and a first general one) looked good on the development set and failed this way.

## Without LoRA support: a merged file

LM Studio, Ollama and Strata cannot load an adapter at run time, so the adapter has to be baked into the weights.
Only this adapter is merged here; LPFchan's LoRA is not part of the merged files.

**Ready-made**, for Unsloth's UD-IQ4_XS:
[Baguvics/Qwen4-35B-A3B-langleak-fix-GGUF](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-GGUF).
`F16/` is for llama.cpp, LM Studio and Ollama; `Q8_0/` is for Strata. The page has the measurements.

**Your own model file** (any quantisation of Qwen4-35B-A3B in GGUF):

```
pip install gguf numpy
python tools/merge_gguf.py --base your-model-00001-of-00002.gguf \
  --lora Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf \
  --out merged/your-model-langleak-00001-of-00002.gguf
```

- Name `--out` like the input; the other files of a split model are linked (or copied) next to it.
- The touched tensors are stored in F16, which keeps the whole change (about 1.5 GB more). Strata reads these
  weights only in quantised types: add `--type q8_0` for it, which keeps most of the change, not all.
- `--dry-run` lists what would change and writes nothing. The merge itself takes several minutes on a CPU and
  needs room for one more copy of the first file.
- Keep the result on an SSD: from a hard disk it ran about 12 times slower in our test.
- Check it by its effect, not by comparing answers word for word (storing the tensors in F16 alone changes some
  answers): `uvx langleak-bench --base-url ... --tier ranked --name merged` against the merged file, and the same
  with another `--name` against the original.

## Known defects

- **Version 1.0 does not leak less than the preview adapter of 2026-12-07.** On the main set, the only set both were
  run on, the preview pair left 18 of 540 and this pair leaves 21; alone 67 and 75. Neither difference is
  significant, and the preview was picked on that set. What 1.0 changes is the next point.
- **Code asked for in a language other than English** was the defect of the preview: asked in Russian for a Python
  function, it sometimes wrote `for i в диапазоне(2, n):` for `for i in range(2, n):`. Version 1.0 was trained
  against that. On the sealed set all 39 answers with code parse, alone and with LPFchan's LoRA; on the main set all
  30. On a third set of 84 such answers 2 still do not parse alone and 6 with LPFchan's LoRA (unchanged model: 0).
  So it is far rarer and not gone: if you ask for code in another language, check that it runs.
- **Names.** Alone, version 1.0 no longer writes "듀오링고 (Duolingo)" for "Duolingo" (0 of 65 first mentions of an
  app; the preview: 7 of 58). Together with LPFchan's LoRA it still does, in Korean answers (8 of 62).
- **Russian** is where the pair leaves the most: 7 of 36 answers on the main set, 4 of 18 on the sealed set
  (there Simplified Chinese has as many).
- **It costs speed.** Not timed for version 1.0. The preview adapter, which has the same shape, cost 7.7% of
  generation speed loaded with `--lora`; LPFchan's LoRA 0.5%.
- **Not measured with version 1.0:** the coding benchmark, the tool-calling test, the model card's exact sampling
  preset, thinking on, and the reading by a native speaker. Those were run with the two earlier builds of the
  adapter and are reported as such [below](#three-builds-of-the-adapter).

## FAQ

Numbers in this section are from the [leaderboard](https://baguvics.github.io/langleak-bench/) (langleak-bench
ranked tier: 180 answers in 15 languages, two seeds, thinking off, Unsloth UD-IQ4_XS unless a quant is named, as
of 2026-12-10). The other tables of this page are the six-seed runs scored with the rules of 0.1.0, so their
counts differ slightly. The adapter was picked on this prompt set, which flatters it; the sealed test set in
the [quick start](#quick-start) is the number to trust (34 of 270 alone, 18 of 270 with LPFchan's LoRA).

### How do I stop Qwen4 putting Chinese characters or English words into its answers in llama.cpp?

Load the 44 MB adapter with `--lora` (see the [quick start](#quick-start)). The unchanged model has 89 answers with
a leak of 180; with this adapter alone 32, together with LPFchan's optional LoRA 7. Rare, not zero.

### How do I fix it in LM Studio or Ollama?

They cannot load an adapter at run time, so use the `F16/` build of
[Baguvics/Qwen4-35B-A3B-langleak-fix-GGUF](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-GGUF). In
llama.cpp that file leaves 27 of 180; LM Studio and Ollama themselves were not tested.

### How do I fix it in Strata?

Use the `Q8_0/` build of the same repository: 35 of 180, against 94 for the unchanged model on Strata.

### Is it my quantization? Should I use Q8 instead of Q4?

A bigger quant does not remove it: Q8_0 has 83 of 180 and the official BF16 weights 84 (another llama.cpp build),
against 89 for UD-IQ4_XS.

### Can I fix it with sampling settings or by switching off MTP or DFlash?

No. Standard sampling gives the same 89 of 180, and over six seeds (540 answers) no drafter, MTP and DFlash2 give
250, 265 and 247, no significant difference.

### Do I need LPFchan's LoRA too?

It is optional. [LPFchan's LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) changes other
weights than this adapter, so they stack; the pair leaves 7 of 180. If the pair is worse on your prompts, load this
adapter alone.

### How do I check that it works on my setup?

Run [langleak-bench](https://github.com/baguvics/langleak-bench) against your server, once with the fix and once
without: `uvx langleak-bench --base-url http://127.0.0.1:8080 --tier ranked --name with-fix`.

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

**Status: version 1.0 of the adapter.** It is the third training run. The first was published as a preview on
2026-12-07; the second was measured and not published as a file. The sampler is unchanged since the preview.

## The measurements in short

The trunk adapter and LPFchan's output-matrix LoRA fix different halves of the problem, and they stack. Main set:
answers with a leak, of 540 (15 languages, 90 prompts, six seeds, thinking off, Unsloth UD-IQ4_XS with the n-gram
table file in Q8_0, as described in the benchmark):

| Variant | Answers with a leak | Controls passed |
|---|---:|---:|
| unchanged model | 263 (48.7%) | 184/186 |
| LPFchan's LoRA v3.1 | 134 (24.8%) | 183/186 |
| trunk adapter v1.0 | 75 (13.9%) | 185/186 |
| **trunk adapter v1.0 + LPFchan's LoRA v3.1** | **21 (3.9%)** | 185/186 |

- LPFchan's LoRA removes most Chinese, Japanese and Korean characters that do not belong (131 answers with one →
  15) and leaves many Latin words (164 → 103). The trunk adapter removes more of the Latin and glued words (164 →
  40, 80 → 16) and leaves more of those characters (28). Together: 1 answer with such a character, 17 with a Latin
  word, 2 with a glued word. The two change disjoint sets of tensors (`output.weight` in one, attention and Gated DeltaNet projections in the other), so the order in the
  `--lora` list cannot matter.
- **LPFchan's LoRA v3.2** (2026-12-08), same prompts and seeds: 130 answers with a leak alone (24.1%; v3.1 134)
  and 22 with trunk adapter v1.0 (4.1%; v3.1 21), controls 183/186 and 185/186. Neither difference is
  significant (p by prompt 1). Alone it has fewer leaks in Traditional Chinese, 11 of 36 answers against 16;
  with the trunk adapter 2 of 36 with both. It was not run on the sealed sets.
- The control column now also parses the code: a control that asks for a Python function passes only if every
  Python block of the answer parses. The preview release counted 186 of 186 for its pair because the check only
  looked for expected words; with the parse rule the preview pair has 179 and this pair 185.
- The 90 prompts are six topics in fifteen languages, so they are not 90 independent units. Every fix has fewer
  leaking answers than the unchanged model in all six topics and in 14 or 15 of the 15 languages; resampling whole
  languages gives 35.0–63.0% for the unchanged model and 1.5–6.9% for the pair.
- **The sealed test set** (90 new prompts, three seeds, 270 answers per variant, scored once with a scorer fixed
  before the first answer): unchanged model 123, LPFchan's LoRA v3.1 68, trunk adapter v1.0 34, the pair 18, the
  pair with `script_guard` 4. No fix was tuned on these prompts. Its hash was written down before the pairs of this
  training run existed; it was not published in advance, so this rests on the project's own record. The set and
  every answer are in the benchmark.
- With the sampler on top the sealed set has 4 of 270. The sampler's price as measured so far: with LPFchan's LoRA
  v3.1 and no trunk adapter it ran the arguments of a tool call into a loop, together with the preview pair two
  brand requests left out the requested term Wi-Fi, and generation is 2.9% slower. It needs a patched build.
- Other trained fixes on the same benchmark, each alone: Cold-ServeLabs' Ungarbled LoRA v2 leaves 111 of 540 on the
  main set and 45 of 270 on the sealed set; RheinIndustries' EuroLangLock LoRA (universal) 51 of 180 on the
  two-seed main set (unchanged model 89) and 86 of 270 on the sealed set. On German, French and Japanese, the
  languages the Ungarbled LoRAs were focused on, the benchmark cannot tell Ungarbled v2 from the trunk adapter (7 of
  108 each). The main set is the home ground of the trunk adapter's first build, which was picked on it.

What it costs, as far as it was measured:

- **Code asked for in another language.** Answers with a Python block that does not parse, or with none:

  | Set | unchanged | LPFchan v3.1 | v1.0 | v1.0 + LPFchan v3.1 |
  |---|---:|---:|---:|---:|
  | sealed set, 39 answers (13 requests, 10 languages) | 0 | 1 | 0 | 0 |
  | main set, 30 answers (5 requests) | 0 | 2 | 0 | 0 |
  | development code set, 84 answers (28 requests, 11 languages) | 0 | not run | 2 | 6 |

  The six of the last cell are Ukrainian, Greek and Russian answers such as `для символ в строка:`. HumanEval+ is
  in English and does not show this kind of failure.
- **Names.** Asked about language-learning apps with no instruction on spelling: 0 of 65 first mentions in brackets
  after a native spelling with version 1.0 alone, 8 of 62 together with LPFchan's LoRA, all in Korean answers
  (unchanged model 0 of 62, LPFchan's LoRA alone 0 of 63).
- **It is not a local change.** On clean text of the unchanged model the adapter's most likely next token differs at
  7.5% of the positions, English and code included (LPFchan's LoRA: 1.0%; both: 7.9%).
- **Tasks: measured on the earlier builds only.** HumanEval+: 146 of 164 tasks solved by the unchanged model, 148
  with the preview adapter, 149 with the second build (exact McNemar p = 0.69 and 0.38). A 60-request tool-calling
  test: 58 correct without an adapter, 59 with either build. Version 1.0 was not run on either. Knowledge,
  mathematics and instruction following were not tested with any build.
- **A reader: the preview only.** In a blind comparison of 24 pairs of Russian answers by the author, a native
  speaker of Russian, the preview adapter's answer was better in 12, no difference in 11, the unchanged model's
  better in 1. Not repeated for version 1.0.
- **Speed.** 7.7% of generation speed for the preview adapter loaded with `--lora`, 2.9% for the sampler; version
  1.0 has the same rank on the same tensors and was not timed.

The numbers, the intervals and the answers behind them:
[langleak-bench, first model measured](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md).

## Three builds of the adapter

The recipe is the same in all three (rank 16, preference loss, two epochs); the pairs differ.

| | Preview (published 2026-12-07) | Second build (not published) | **Version 1.0** |
|---|---:|---:|---:|
| Pairs | 715 | 608: the 715 without rewritten names and without topics of an evaluation set | 1,085: those 608 and 477 from requests for code |
| Main set, alone, of 540 | 67 | 62 | 75 |
| Main set, with LPFchan v3.1, of 540 | 18 | 29 | 21 |
| First sealed set, alone, of 270 | 39 | 39 | not run |
| First sealed set, with LPFchan v3.1, of 270 | 10 | 10 | not run |
| Second sealed set, alone, of 270 | not run | 31 | 34 |
| Second sealed set, with LPFchan v3.1, of 270 | not run | 11 | 18 |
| the same with `script_guard` | not run | 4 | 4 |
| Second sealed set, code answers that parse, alone / with LPFchan v3.1, of 39 | not run | 36 / 27 | 39 / 39 |
| Main set, code answers that parse, alone / with LPFchan v3.1, of 30 | 24 / 23 | 28 / 28 | 30 / 30 |
| Development code set, alone / with LPFchan v3.1, of 84 | not run | 75 / 68 | 82 / 78 |
| Names in brackets after a native spelling, alone / with LPFchan v3.1 | 7 of 58 / 13 of 60 | 3 of 59 / 8 of 64 | 0 of 65 / 8 of 62 |
| Main-set controls with the parse rule, alone / with LPFchan v3.1, of 186 | 180 / 179 | 184 / 182 | 185 / 185 |
| Hard controls, alone / with LPFchan v3.1, of 96 | 96 / 94 | 95 / 96 | 96 / 96 |
| Same most likely next token as the unchanged model | 91.9% | 92.4% | 92.5% |

How to read it:

- **Leaks: the three builds are not told apart.** Main set, alone: 67, 62, 75; no pair of them differs
  significantly (preview against 1.0: p by prompt 0.15; second against 1.0: 0.23). With LPFchan's LoRA: 18, 29, 21
  (preview against 1.0: 0.8; second against 1.0: 0.26). First sealed set: the preview and the second build are level,
  39 and 39, 10 and 10. The preview was picked on the main set, and 10 of its 60 training requests share a topic
  with an evaluation set, so its main-set numbers flatter it; it has no row on the second sealed set, and version
  1.0 has none on the first, which was used up before it was trained.
- **On the second sealed set version 1.0 has more leaks than the second build in the pair: 18 against 11** (4
  prompts with fewer leaks, 11 with more, p by prompt 0.12, +2.6 points with a 95% interval from +0.0 to +5.2);
  alone 34 against 31 (p 1). With `script_guard` both pairs have 4. On the main set the same comparison went the
  other way (21 against 29).
- **Why 1.0 was released all the same: its code parses.** In the pair, 12 of the second build's 39 sealed code
  answers are not valid Python (translated keywords in Russian, Ukrainian, Greek and Arabic answers); version 1.0
  has none. The rule for choosing between the two was written down before any leak number of the third run
  existed, on the development sets: release it if it is not significantly worse on leaks and has fewer code
  failures. Both held (table above). The sealed result was then seen before the release was confirmed, so the
  choice was made knowing the 18 against 11.
- **Russian, alone:** version 1.0 leaves 9 of 36 Russian answers on the main set with a leak, the second build 1,
  the preview 5 (unchanged model 23). In the pair: 7, 10 and 6. The per-language table is in the benchmark.
- **Measured on the earlier builds only:** HumanEval+, the tool-calling test, the blind reading, speed, the model
  card's sampling preset (pair: 7 of 180 with the preview, 11 with the second build; unchanged model 95), thinking
  on (second build with LPFchan v3.1: 2 of 60; unchanged model 26), the eight-seed run on Latin-script languages
  and the prompts of another project. The benchmark's page says for each table which build it is.

## Files and settings

The command is in the [quick start](#quick-start). Several adapters go into one `--lora`, separated by commas. `GET /lora-adapters` on the running server lists what
was loaded and at which scale.

**The base model file.** The runs used revision `85a51187d937` of 2026-12-04 of
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF); its first file was replaced there
on 2026-12-07. The hashes and the download steps are on the
[benchmark page](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md#results).

**What the numbers were made with.** The second file of the command is LPFchan's LoRA. Every number on this page was
measured with its version 3.1 (sha256 `07c52edf…8320`, full hash in the table below) unless the sentence says v3.2.
Version 3.2 came out on 2026-12-08 under the same file name; by its changelog only the part for Traditional Chinese
changed. With it this pair leaves 22 of 540 answers with a leak on the main set and passes 185 of 186 controls (with
v3.1: 21 and 185); alone or with this adapter it cannot be told from v3.1 (numbers under
[The measurements in short](#the-measurements-in-short)).

The numbers were measured with the n-gram table file of the Q8_0 quantisation standing in, under that name, for
the second file of UD-IQ4_XS ([the two download steps](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md#results)). With the table file that
UD-IQ4_XS ships nothing was measured.

**Mac (MLX):** a community build with both adapters merged into an MLX quant exists:
[Lemmy45/Qwen4-35B-A3B-langleak-mlfix-oQ8e-mtp](https://huggingface.co/Lemmy45/Qwen4-35B-A3B-langleak-mlfix-oQ8e-mtp).
Its author calls it an experimental stopgap: the adapters are rounded into an existing quant, so the trunk part
survives only partly. Not measured here.

| File | From | sha256 |
|---|---|---|
| trunk adapter v1.0: `Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf` (1,025 pairs trained on, epoch 2) | [Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA), with the PEFT files | `1a92e5505c3eb7e90ee7830d0c8d2e0d2b8f1093bcf6f14ebdcc5c698bf69330` |
| trunk adapter, preview: `preview/Qwen4-35B-A3B-langleak-fix-LoRA-F16.gguf` (715 pairs, epoch 2) | the same repository, in the folder `preview/` since version 1.0 was uploaded; kept for the rows measured with it | `3888a9cf3a7b613835464de97e2528d02d6124f1b22b02917f4f128a7f54cab1` |
| LPFchan's LoRA v3.1, `qwen4-35b-a3b-multilingual-fix.gguf` | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), an earlier revision of the file that is v3.2 today (v3.2, used only where the text says so: sha256 `b126f7b39ce909caab34ba9ab9eb5eb5d69d360bbd56f5367326f49e48979554`) | `07c52edfee69cc9b1bfadab5ed9a1ec11a4286dc312ef7392f7068256bbe8320` |

The published v1.0 file holds the same tensors, byte for byte, as the file the measurements were made with
(sha256 `9acbaefa45a9556e7b95d53bbfe92586c8113dfd5d3e78d3eb3c25196a6da16c`); only the string `general.name` in its
header was changed, from a leftover folder name. The same holds for the preview file (measured file
`308a386fa82ca51b37fb48c27d9c7fb43034b0d0807ac013f675d59940ce98b7`).

The measurements were made at the model card's setting for thinking off (temperature 0.7, top-p 0.8, top-k 20)
without its presence penalty of 1.5. With the penalty, which is the card's exact preset, the two-seed run of the
earlier builds gives 95 answers with a leak of 180 for the unchanged model (89 without the penalty), 34 for the
preview adapter and 19 for the second build (21 and 18), and 7 and 11 for their pairs with LPFchan's LoRA (6 and
10). Version 1.0 was not run with the penalty. At temperature 1.0 every variant leaks more; the figures are in the
benchmark.

**The sampler**: [sampler/README.md](sampler/README.md) says how to patch and build llama.cpp. A request then
carries `"script_guard": true`.

## What is in the repository

| Part | What it is | Needs |
|---|---|---|
| `train/` | the recipe of the trunk adapter: pair builder, the builder for pairs from code requests, training script, setup for a rented GPU, tests | stock llama.cpp for the pairs, one rented GPU for training |
| `data/train/pairs_v3.jsonl` | the 1,085 pairs of version 1.0 (1,025 trained on, 60 held out) | nothing |
| `data/train/pairs.jsonl`, `pairs_v2.jsonl` | the 715 pairs of the preview and the 608 of the second build | nothing |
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
The run of version 1.0 over 1,025 pairs took 33 minutes after the model download; the preview's run over 715 pairs
about 11.

## Limits

- **Code in another language is better, not solved.** See the table above: 6 of 84 answers of the pair on the
  development code set still hold a translated keyword. The pairs teach "no other script inside code"; they do not
  teach English identifiers, and a function named in the language of the answer is valid Python and is left alone.
- **The pair is better on average, not in every case.** The numbers above are averages over 15 languages, text
  prompts and one quantisation. In Simplified Chinese the pair shows no gain over the trunk adapter alone on the
  main set (2 of 36 alone, 2 with LPFchan's LoRA v3.1, 4 with v3.2). A user reports the opposite order for a
  Chinese question about an image on another quantisation: the trunk adapter alone leaked least, the pair more,
  LPFchan's LoRA alone most
  ([discussion](https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA/discussions/1)). Prompts with
  images, other quantisations and many languages are not measured here. If the pair is worse on your case, use the
  trunk adapter alone, and a report is welcome.
- **Names in the pair.** The pairs of version 1.0 hold no rewritten brand names (about 11 of the preview's 715
  pairs did, which is where "YouTube" → "यूट्यूब" came from). Alone the defect is gone on the check that exists;
  with LPFchan's LoRA Korean answers still put a native spelling first.
- **No capability benchmark for version 1.0 itself.** HumanEval+ and the tool test were run with the two earlier
  builds, which share its recipe and most of its pairs. For 1.0 there is the share of changed top tokens (7.5%, as
  the earlier builds), the code check and the controls. Knowledge, mathematics and instruction following were
  tested with no build.
- **The detector built the training data.** A pair was kept only when the corrected answer was clean by the
  benchmark's detector, and the corrections were generated with `script_guard` on. The benchmark's second detector
  and its audit are the checks against this.
- **Topics of training and evaluation.** The preview trained on 10 requests whose topic an evaluation set also has;
  the second build and version 1.0 drop them (`train/topic_overlap.py`). The 58 code requests written for version
  1.0 ask for small programs, as the code controls do: 17 of them are closer than the threshold to a code control
  by wording. One was dropped; 16 were kept because they ask for a different program. The list is in
  [train/README.md](train/README.md).
- **Kinds of task.** Trained and tested with thinking off, on essays, explanations, letters, short stories of up to
  about 400 words and short programs. Long conversations and retrieval contexts are not measured; thinking on was
  measured on a small set with the second build only.
- **One quantisation, one runtime.** UD-IQ4_XS in llama.cpp. Other quantisations, vLLM, SGLang, MLX, LM Studio and
  Ollama were not tested; the merged GGUF build was measured in llama.cpp and Strata only.
- **Traditional Chinese** is the trunk adapter's weak spot when loaded alone (13 of 36 answers with a leak; unchanged
  model 29). LPFchan's LoRA handles it, and together they leave 2 of 36.
- **`script_guard`** sees scripts, not languages, so it cannot remove an English word from a German sentence. The
  first one or two words of an answer are not guarded. Together with an adapter it can drop a wanted Latin word, and
  with LPFchan's LoRA v3.1 it caused a loop inside a tool call.

The full list, with the measurements behind each point, is under
[Limits](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md#limits) in the benchmark.

## What is next

Nothing: this project is finished (see the status note at the top). Issues are still answered. Not done and now not
planned: capability tests for version 1.0, other quantisations and runtimes.

## Credits

- yi-sudo ([qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix), Apache-2.0): the cause analysis and the
  hidden-state probe.
- LPFchan: the output-matrix LoRA idea and the adapter this one is stacked with.
- Max77788990: the German ORPO recipe that `train/` extends to many languages.
- JVrachnis: the `logit_bias` rule.
- Unsloth: the UD-IQ4_XS GGUF and the training library.
- Fitting text for `tools/` comes from Wikipedia (CC BY-SA) and is downloaded at run time, not redistributed.
- hermitdave/FrequencyWords (CC BY-SA 4.0): the list of common English words used to choose which capitalised pieces the head lowers; downloaded by the user to `data/en_50k.txt`, not redistributed.
- `tools/llama-embd-rows.patch` is a change to llama.cpp (MIT).
- The full credits, with everyone whose reports and prompts went into the measurements, are in langleak-bench.

## Licence and citation

Apache-2.0, see [LICENSE](LICENSE). To cite: [CITATION.cff](CITATION.cff); for the measurements, cite the
benchmark: DOI [10.5281/zenodo.25027455](https://doi.org/10.5281/zenodo.25027455). Sources: [references.bib](references.bib).
