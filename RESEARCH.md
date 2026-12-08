# Language leaks in Qwen4-35B-A3B: what exists, what is missing, what to build

Status: sections 2 to 10 were written before any model was run and are kept as the reasoning behind the kit; the
GPU runs followed on 2026-12-06 and 2026-12-07 and are summarised in section 0, including the trunk adapter that
sections 1 and 5 still describe as future work. Numbers marked **[measured here]** come from
the scripts in this directory, **[reported]** numbers are quoted from the public thread
[QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) and the linked model cards, **[estimate]** numbers are
calculations that a run still has to confirm.

## 0. Measured on 2026-12-06 and 2026-12-07

Setup: Unsloth UD-IQ4_XS GGUF (with the Q8_0 n-gram table file of the same repository), llama.cpp `db7654fe6`, RTX 5070 Ti 16 GB, Ryzen 5 9600X, 32 GB RAM, Windows 11,
thinking off, temperature 0.7, top-p 0.8, top-k 20, speculative decoding on. All **[measured here]**.

The result tables are on the [Qwen4-35B-A3B page](https://github.com/baguvics/langleak-bench/blob/main/results/qwen4-35b-a3b/README.md)
of [langleak-bench](https://github.com/baguvics/langleak-bench); they are generated from the answer files in its
`results/qwen4-35b-a3b/` by its `eval/tables.py`, and this file does not repeat them. Paths that start with `eval/`
in this file mean that repository. In short, answers with a leak or broken, of 540 (6 seeds):
stock 263, LPFchan's LoRA v3.1 134, trunk adapter 67, both adapters 18, both with `script_guard` 4. Of 180 (2 seeds):
`script_guard` alone 35, LPFchan's LoRA v3.1 with `script_guard` 9.

What the README does not hold:

- The prediction of section 1 held: the head LoRA removes scripts, the sampler removes glue and stray Latin, and the
  combination is better than either (89 → 9 of 180 with v3.1). What that pair leaves is in Thai, Japanese and Chinese
  (3, 3 and 3 answers).
- `script_guard` costs 2.9% of generation speed, the Cyrillic-only sampler v1 costs 15.7%, both measured by
  alternating the sampler off and on inside one server process (`eval/bench_speed.py`). Two separate server launches
  differ by about ±5%, and a run right after a compile was 10% slower, so launch-to-launch comparisons cannot show a
  cost of this size.
- `logit_bias` works on leaks but llama-server took 11–55 s to parse each request with 105,000 to 240,000 bias entries.
  That makes it unusable for interactive chat as it is; the thread reported only the 3% generation cost.
- Part 4 of the recommendation (an own head LoRA) is blocked: llama.cpp `db7654fe6` aborts in embeddings mode with
  this architecture (`GGML_ASSERT ... tensor read out of bounds` in `ggml-backend.cpp`), with and without warm-up, so
  `tools/capture_hidden.py` has nothing to read. The kit therefore uses LPFchan's LoRA as the weight layer for scripts.

Trunk adapter (the ORPO route of sections 3 and 5), all **[measured here]**:

- Data: 715 pairs of the model's own answer with a slip and the same answer with only the slip replaced, 16
  languages, built locally by `train/make_pairs.py`. No ready-made pairs for this model were found online on
  2026-12-06 (a search of the Hugging Face dataset index and a web search); the thread says the German author's 606
  pairs are not released.
- Training: rank 16 on the attention and Gated DeltaNet projections (16.25 M parameters), 2 epochs, NLL plus 0.1 ×
  the ORPO odds-ratio term on the differing stretches. 11 minutes per run, 36.4 GiB of VRAM at the peak. The first
  rental (RTX PRO 6000 Blackwell 96 GB) lasted 2 h 24 min including the 106 GiB download and seven training runs; the
  second (L40S 48 GB, 2026-12-07) 45 minutes for one run on the repaired pairs.
- The adapter from the first 482 pairs gives 30 of 180 alone and 9 with the sampler. Four epochs instead of two make
  the held-out NLL worse (0.682 → 0.706).
- The preference term: plain NLL on the same pairs gives 45 answers with a leak or broken instead of 21 (715 pairs,
  28 prompts better and 7 worse, p = 5e-4) and 37 instead of 30 (482 pairs, 19 and 14 prompts, p = 0.49). One training
  run per cell; the held-out pairs did not show the difference.
- Cost: 7.7% of generation speed when loaded unmerged (16 pairs, adapter scale 0 and 1 alternating inside one server
  process, 112.6 → 103.9 tok/s, speculative decoding on) and 0.3 GB of VRAM. Merging it into the GGUF was not tried.
- A first run with thinking on (60 answers) is not reported: the token limits were sized for thinking off, and 23 to
  26 of the 60 answers came back empty in every variant, so the counts are not comparable.
- Not measured: long conversations, other task types than the benchmark's essays, explanations, letters and stories.

## 1. Recommendation

After the runs of section 0 the pick of the first release (2026-12-07) was: the trunk adapter in its preview build
together with LPFchan's LoRA v3.1 on stock llama.cpp (263 → 18 answers with a leak of 540, 94 of 96 hard controls
passed, nothing to build), and `script_guard` on top where the patched build is available (263 → 4) or where no
adapter can be loaded (89 → 35 of 180 alone). Of the 186 ordinary controls none failed by the check of that
release, which only looked for expected words; since the code of an answer must also parse, that pair passes 179
of 186. The current pick is version 1.0 of the trunk adapter with the same LoRA (263 → 21 of 540, 185 of 186
ordinary controls, 96 of 96 hard controls); the README has the numbers. Two later runs are in the README only: Cold-ServeLabs' Ungarbled LoRA on the same
sets (120 of 540 alone, 42 with the trunk adapter) and a 60-request tool-calling test (no variant differs from the
unchanged model). The base model of all runs is UD-IQ4_XS with the n-gram table file in Q8_0; see the README.
The text below is the plan as it was written before the runs.

Build one small kit with four parts, in this order of certainty:

1. **A reproducible cross-fix benchmark** (`eval/`): 15 languages, 90 prompts plus 31 controls, paired seeds, one
   detector whose rules reproduce the thread's published counts. Nobody has compared the community fixes on the same
   GGUF with the same prompts and counting rules. This part is done and only needs GPU time.
2. **`script_guard`** (`sampler/`): the context-aware llama.cpp sampler generalised from Cyrillic to any script. It
   targets what the weight fixes leave: words glued together across scripts and stray Latin words inside non-Latin
   text. Measured cost: 2.9% (median of 24 paired answers, sampler off and on alternating inside one server process, 114.2 → 111.6 tok/s).
   The first version was reported at 12%.
3. **Zero-patch `logit_bias` files** for 16 languages (`tools/make_logit_bias.py`): the rule JVrachnis posted, ready
   to paste into a request. Works on any stock llama.cpp, LM Studio or other OpenAI-compatible server today.
4. **A head LoRA with glue-aware penalties** (`tools/fit_head_lora.py`), loaded with `--lora`. Conditional: publish it
   only if it beats LPFchan's LoRA on glued words in the benchmark. If it does not, the kit recommends LPFchan's
   LoRA as the weight layer and says so.

Why this and not one "universal" fix: the leak has two parts with different best tools.

- **Wrong script** (a Chinese character in a Russian sentence). The model's last hidden state says which language is
  being written, so a low-rank edit of the output matrix can push the wrong scripts down. That costs nothing at run
  time, needs no patch, and already exists for llama.cpp (LPFchan's LoRA).
- **Wrong word boundary or wrong Latin word** (`specialный`, "geht likely zu weit", a Latin fragment inside a Thai
  word). The hidden state does not separate "a brand name is due here" from "a slip is about to happen"; the position
  inside the word and the logit margin do. That is a decode-time decision, and a sampler sees both.

So the answer to "program or weights" is both: weights for scripts at no cost, the sampler for glue and stray Latin
at a measured 2.9%. Neither fixes English words inside German or French; only real fine-tuning has moved that number so far. The trunk adapter of section 0 is that fine-tuning.

## 2. The problem in numbers [reported]

| Reporter | Language | Stock leak rate | Notes |
|---|---|---|---|
| tgget | Russian | 25/60 answers (temp 0.7, top-p 0.8), 8/40 greedy, 27–30/40 with thinking | Qwen3.6: 2/60 |
| eres2k | German | CJK in 46/400, any foreign script in 56/400 | |
| TomH | several | Han in 3–8% of answers, up to 20% in some German groups | Qwen3.6: 0/140 |
| JVrachnis | Greek | 13/50 | |
| mozeal | Thai | 36–39/170; with a "Thai only" system prompt 47/170 | Qwen3.6: 6/170 |
| christianhaberl | German | 6–9/12; 15/15 on 400-word pro/contra essays | length and domain matter |
| k3dani | Hungarian | Han in 3/24; unknown words 10.0 per 1,000 against 3.4 for Qwen3.6 | bits per character +30% |
| lang_guard author | Russian | 45/51 at card sampling, 32/51 at 0.7/0.8 | non-public prompt set |

Cause, as established in the thread: not the quantisation, the runtime or the sampler settings. A linear probe on the
last hidden state finds the language with 99.7% accuracy, so the model knows what it is writing. The rows of the
output matrix for Han and ASCII tokens have larger norms than the rows for Cyrillic, Greek, Hangul or Thai, and the
correct word usually sits at rank 2, within about one logit.

**[measured here]** on the output matrix of the UD-IQ4_XS GGUF (stored as Q6_K), `tools/vocab_stats.py --norms`:

| Token class | Tokens | Mean row norm | Relative to Han |
|---|---|---|---|
| Latin lowercase word piece, no leading space (glue) | 24,644 | 0.902 | 110% |
| Latin other, no leading space | 30,546 | 0.840 | 103% |
| Han | 53,434 | 0.819 | 100% |
| Latin other, leading space | 24,537 | 0.793 | 97% |
| Latin lowercase word, leading space | 44,245 | 0.784 | 96% |
| Latin with diacritics | 14,497 | 0.753 | 92% |
| Kana | 3,561 | 0.735 | 90% |
| Devanagari | 956 | 0.731 | 89% |
| Arabic | 8,802 | 0.720 | 88% |
| Greek | 1,543 | 0.714 | 87% |
| Hangul | 6,807 | 0.713 | 87% |
| Cyrillic | 18,580 | 0.709 | 87% |
| Hebrew | 520 | 0.708 | 87% |
| Thai | 5,737 | 0.663 | 81% |

This reproduces yi-sudo's table (Han 0.816, ASCII 0.823, Cyrillic 0.709, Hangul 0.713, Thai 0.663) on a different
quantisation. The split of Latin by word position is new: **the Latin pieces that continue a word have the largest
norms of all**, larger than Han. That fits the "glued word" symptom. Caveat: there is no Qwen3.6 comparison here, and
continuation pieces having larger norms may be normal for BPE vocabularies; it is a lead, not a proof.

## 3. The fixes compared

| Fix | Kind | Works in llama.cpp GGUF | Languages | Result [reported] | Speed cost | Limits |
|---|---|---|---|---|---|---|
| yi-sudo hidden-state probe (`qwen4-langfix`, Apache-2.0) | decode-time: `logits += β·A·softmax(D·h+b)` | No, SGLang only | about 20 groups | 85/210 → 11/210; second set 21/80 → 2/80; GSM8K 196 → 194; KL 0.001 | not stated | Russian strict count 38/48 → 9/48, Greek 16/50 → 5/50; German: English words 37 → 8 but still 8/12 essays; needs the hidden state at decode time |
| LPFchan head LoRA v2.0 (Apache-2.0) | weights: rank-29 LoRA on `output.weight` | **Yes**, `--lora`, 14.5 MB | many script groups | Thai on Q4_K_M: Han/Kana/Hangul 43 → 1 (temp 0), 66 → 6 (card), 86 → 9 (thinking); MMLU and GSM8K unchanged; KL 0.0014 | none when merged (about 166 tok/s before and after) | Latin glued into a Thai word 23/40/57 → 17/24/44; stray Latin in Cyrillic text 10/23 → 14/24 (not improved); Latin-script languages get no Latin penalty by design |
| LPFchan head LoRA v3.1 (Apache-2.0, 2026-12-06) | weights: rank-37 LoRA on `output.weight`; adds an English-word penalty for Latin-script languages (v3.0) and a Latin penalty in the Cyrillic and Greek columns (v3.1) | **Yes**, `--lora`, 17.7 MiB | 36 detectors, 60+ languages | on UD-IQ3_S, thinking on, T = 1.0: German answers with an English slip 30.2% → 11.9% (2.82 → 0.64 per 1,000 words); other European Latin languages 5/13 → 0/14; stray English in Russian, Ukrainian, Bulgarian and Kazakh 69 → 4 words; KL 0.0065 | not stated | measured here in section 0: Russian is not improved on this benchmark |
| Wisp rank-3 edit for Thai (centillex, MIT tool, Apache-2.0 weights) | weights: closed-form rank-3 edit of `output.weight` | Yes, as a full 36 GB GGUF | Thai only | Han/Kana/Hangul 43/66/86 → 0/0/0; Latin glued into Thai 23/40/57 → 0/3/1; office tasks 72.0 → 76.2 | none | one language per edit; needs the BF16 head and a Rust build; rewrites the head as Q8_0 |
| maxmaussner ORPO LoRA, German (round 1 not released; round 2 released 2026-12-06, Apache-2.0, `Max77788990/Qwen4-35B-A3B-German-Fix-LoRA`) | weights: QLoRA r=16 on attention and DeltaNet projections; 606 preference pairs in round 1, 1,357 on-policy pairs in round 2 | Yes, `--lora` | German | 62 held-out prompts, thinking on, T = 1.0: answers with an English word 63% → 23% (round 1) → 11% (round 2); 3.25 → 0.24 per 1,000 words; real slips in 5/62 after a hand check | −6% | one language; answers about 17% longer; not run here |
| k3dani row scaling | weights: Han rows of the head × 0.7 | Yes, after re-export | Hungarian tested | Han 3/24 → 0/24; unknown words 10.0 → 6.8 per 1,000 | none | blunt; hurts requested Chinese; misspelt native words remain |
| JVrachnis `logit_bias` | decode-time, static: ban other scripts, −4 on Latin tokens | **Yes**, no patch | any, one file per language | Greek 13/50 → 0–2/50; 12/12 tool calls still pass | −3% (53.2 → 51.5 tok/s) | static: the user has to pick the language; Latin names and code are penalised everywhere; the ban alone does not help (13 → 10) because the slip moves to another language |
| `lang_guard` v1 (thread comment 7436523750) | decode-time, context-aware sampler | Yes, patched build | Cyrillic only | Russian 32/51 → 3–5/51 at 0.7/0.8; no glued words in any run | −12% (123 → 108 tok/s) | bans CJK everywhere, so it breaks Chinese, Japanese and Korean answers and requested translations; 2/14 truncated tool-call JSON with the guard against 0/11 without, on a small sample |

**[measured here]** `tools/inspect_lora.py` on LPFchan's file: rank 29, alpha 29; penalties per language column are
−4.80 for Han, −3.60 for other foreign scripts, −1.21 for lowercase Latin in the Cyrillic column (−1.53 to −1.80 in
the other non-Latin columns, 0 for Latin-script groups), −0.54 for other Latin. **Glued and space-prefixed Latin
pieces get exactly the same penalty.** Together with the norm table above, this is the likely reason the LoRA does not
reduce glued and stray Latin: the class with the highest norms gets the weakest push. mozeal's Thai comparison points
the same way: the language-specific edit penalises bare lowercase ASCII fragments by −7.0 and removes them (57 → 1),
the multilingual LoRA does not (57 → 44).

Another limit of every detector-times-penalty edit **[reported]**: on real chat text the detector reaches only about
0.15 of its nominal strength (maxmaussner), and turning the scale up to ×3 produces hybrids ("networkschwach").

## 4. Program or weights

| | Head LoRA (weights) | Context-aware sampler (program) |
|---|---|---|
| Needs a patched llama.cpp | No. `--lora file.gguf`, or merge into the GGUF | Yes, until it is merged upstream |
| Works in LM Studio, Ollama and other wrappers | Yes, if merged into the GGUF | No |
| Tied to the model | Yes: one adapter per base model, any quantisation of it | Not by design: it reads the vocabulary of the loaded model. Its margins were set on Qwen4, and it was run on no other model |
| Speed cost | none merged; unmerged it adds rank × (2048 + 248,320) ≈ 7.3 M multiply-adds per token at rank 29, which is negligible **[estimate]** | 0.10 ms per call in the unit benchmark and 0.22 ms per call inside the server, about one call per generated token **[measured here]**; end to end 2.9% (median of 24 paired answers, sampler off and on alternating inside one server process, 114.2 → 111.6 tok/s) **[measured here, `eval/bench_speed.py`]**; v1 cost 12% end to end **[reported]**. Speeds of two separate server launches differ by about ±5% on this machine, and a run started right after a compile was 10% slower, so only the alternating measurement is used for this row |
| Wrong script | Strong (43 → 1, 85 → 11) | Strong, with a margin so requested translations pass |
| Glued words, stray Latin in non-Latin text | Weak with the current tiers (section 3); a glue-aware tier is untested | Strong: the rule knows the word boundary (v1: no glued words in any run) |
| English in German or French | No | No |
| Simplified in Traditional Chinese, Chinese forms in Japanese | Yes, the detector separates them | No, it sees scripts only |
| Misspelt native words | No | No |
| Failure mode | hybrids when too strong; quality drift is measurable with KL | blocks a legitimate name when the model is unsure; needs testing with grammars and tool calls |

Can a hidden-state fix like yi-sudo's run inside llama.cpp? Checked in the source (`src/models/qwen4exp.cpp`): the
logits are exactly `output.weight · h`, with no bias and no extra norm, where `h` is the `result_norm` tensor. Three
routes follow.

1. **A LoRA on `output.weight`** is the linear version of the probe (no softmax). This exists and is free.
2. **Reading `h` through the embeddings output** during generation is possible but makes the server output all
   positions and needs a larger patch. Not worth it.
3. **Recovering the probe from the logits** *(untested idea)*: because `z = W·h` and `W` has full column rank,
   `D·h = (D·W⁺)·z`. A sampler could evaluate yi-sudo's detector from the logits alone, using a few thousand rows of
   `W`, without touching the graph. The catch is that `W⁺` has to be computed per quantised GGUF. This is listed as
   an experiment for the GPU day, not as a deliverable.

## 5. Can a weight fix be trained on the test machine

Test machine: RTX 5070 Ti 16 GB, Ryzen 5 9600X, 32 GB RAM, Windows 11. Model layout **[measured here]** from the
GGUF header: vocabulary 248,320, width 2,048, 41 blocks, `output.weight` 2,048 × 248,320 (Q6_K, 398 MiB), not tied to
`token_embd.weight`; main shard about 18.9 GiB; the n-gram table `per_layer_token_embd` is 128 × 160,003,584 values
(Q8_0, 20.3 GiB) in the second shard.

| Approach | Memory | Time | Verdict |
|---|---|---|---|
| Head LoRA in closed form (ridge detector on cached hidden states × fixed penalty tiers) | hidden states: 4 KB per token as float16, about 1.2 GB for 300k states; the solve is a 2,048 × 2,048 system | capture at prompt-reading speed (2,000–2,900 tok/s on this machine): 5,001 passages of about 120 tokens ≈ 5–10 min of GPU **[estimate]**; fit: seconds to a minute on the CPU | **Yes.** Needs no PyTorch. The scripts are ready (`tools/capture_hidden.py`, `tools/fit_head_lora.py`), the fit passes a self-test on synthetic data |
| Head LoRA with learned penalties (softmax loss over the vocabulary, low rank) | 8 M parameters at rank 32; one epoch over 300k states is about 1.5 × 10¹⁴ multiply-adds | minutes per epoch on the GPU, tens of minutes on the CPU **[estimate]** | Yes, but needs PyTorch (about 2.5 GB download) and a float copy of the head. Only worth it if the fixed tiers fall short |
| Full-rank head training | 508.6 M parameters: 2.0 GB in float32, about 8 GB with gradient and Adam state | under an hour **[estimate]** | Fits in 16 GB, but a full-rank edit cannot ship as a small adapter; no reason to prefer it |
| QLoRA on the trunk (the ORPO route) | base weights are 105.9 GiB in BF16 (56.8 B parameters with the 20 B n-gram table and the 2 B MTP module, Hugging Face API 2026-12-06). Plain bitsandbytes would shrink little: the experts are stacked 3-D parameters (60 GiB in BF16) and the n-gram table is an embedding (38 GiB) **[read from the safetensors headers and the transformers model code, `train/model_sizes.py`]**. Unsloth packs the experts into 4 bits itself and keeps the table off the GPU: 19.8 GiB of VRAM after the load, 36.4 GiB peak while training, process RAM up to 43 GiB **[measured here on a rented GPU]** | 0.43 s per pair: 11 minutes for 2 epochs over 677 pairs with exports and held-out passes **[measured here]**; the reference reports about 75 min for 606 pairs, hardware not stated | **No** on this machine (16 GB). Run on a rented 96 GB GPU; the retraining ran on a 48 GB GPU with the same peak **[measured here]**. Needs 200 GB of disk for the base model |

Written before any measurement, this section said that a head-only fix cannot help with English inside Latin-script
languages. The measurement says otherwise: LPFchan's output-matrix LoRA v3.1 takes the answers with an English word
in German, French, Spanish and Hungarian from 23 to 3 of 192 (the trunk adapter: 2). What a head-only fix leaves are
Latin words in non-Latin-script answers and glued words (README, six-seed table).

## 6. Datasets

Checked through the Hugging Face API on 2026-12-06. "Fit" means text used to read hidden states for the detector;
"eval" means prompts or references used only for scoring. Nothing below is redistributed by this kit: the scripts
download what they need, and a LoRA fitted on hidden states contains no text.

| Dataset | Licence | What it is | Use here |
|---|---|---|---|
| `wikimedia/wikipedia` (20231101) | CC BY-SA 3.0 and GFDL | encyclopaedia text, 300+ editions | **Fit**, used now: 5,001 opening paragraphs from 33 editions (`tools/build_corpus.py`) |
| `openlanguagedata/flores_plus` | CC BY-SA 4.0, gated (automatic) | 2,009 parallel sentences in 200+ languages | **Fit** on `dev` for balanced groups; **eval** on `devtest` only. Needs a logged-in download |
| `facebook/flores` (FLORES-200) | CC BY-SA 4.0, gated (automatic) | the older release of the same set | cite; LPFchan fitted on its `dev` split |
| `openlanguagedata/oldi_seed` | CC BY-SA 4.0 | seed sentences for low-resource languages | fit, for groups Wikipedia covers badly |
| `CohereLabs/aya_dataset` | Apache-2.0 | human-written prompts and answers in 65 languages | **eval** prompts in real chat style; fit in chat format |
| `google/wmt24pp` | Apache-2.0 | English to 55 languages, human references | **eval** for translation requests, the control case |
| `facebook/belebele` | CC BY-SA 4.0 | reading comprehension in 122 languages | **eval** for regressions in understanding |
| `Helsinki-NLP/tatoeba` | CC BY 2.0 | short sentences, hundreds of languages | fit, short everyday sentences |
| `google/smol` | CC BY 4.0 | translations for low-resource languages | fit, optional |
| `HPLT/HPLT2.0_cleaned` | CC0-1.0 | cleaned monolingual web text, 75 languages | fit at scale, the most permissive option |
| `HuggingFaceFW/fineweb-2` | ODC-By 1.0 | web text, 1,000+ languages, terabytes | fit at scale by streaming a sample; never download whole |
| `allenai/c4` (multilingual) | ODC-By | web text | alternative to FineWeb-2 |
| `uonlp/CulturaX` | no licence field, gated | mixed mC4, OSCAR, Wikipedia | avoid |
| `cis-lmu/Glot500`, GlotLID corpus | "other" / manual gate | mixed sources | avoid |
| `yi-sudo/qwen4-langfix` result files | Apache-2.0 | 210 + 210 labelled answers and the community samples | **detector validation**, used now |
| GSM8K, MMLU | MIT according to their cards (not re-checked here) | maths and knowledge questions | regression checks, as the thread already uses them |

Of the 121 evaluation prompts in `eval/prompts.json` (90 plus 31 controls), the short prompts `s1`, `s2` and `s3` are
taken from yi-sudo/qwen4-langfix (its `s1`, `s6`, `s5`; Apache-2.0; identical in most of the seven shared languages,
reworded by a few words in the rest, and translated for the other eight). The other prompts and all controls were
written for this kit.

## 7. The detector

`eval/detect.py` counts, per answer: characters from CJK scripts the language does not use (`cjk`), characters from
any other foreign script (`other`), words that mix scripts (`glued`), Latin words between native words outside
brackets, quotes, bold and code (`latin_mid`, and its lowercase subset `latin_lower`), and, for Latin-script
languages, words from a short English function-word list (`english`). Two summary flags: `any_thread` follows the
loosest rule used in the thread, `any_strict` keeps only lowercase stray Latin.

**[measured here]** `eval/validate_detector.py` against yi-sudo's published answers:

- baseline set: 85/210 flagged, the same 85 answers; fixed set: 11/210, the same 11. Agreement 210/210 on both.
- community samples, baseline: Russian 39/48 by the thread rule and 38/48 strict (published: 39 and 38); Greek 16
  (16); German CJK 9/12 and English 7/12 (match); Hungarian Han 3; Thai Han 10; Korean Han 28; Simplified in
  Traditional Chinese 13.
- on the fixed community samples this detector is slightly stricter for Russian (21 against 16) and, having only a
  word list, undercounts English in German (3 against 8 found with a frequency dictionary). English counts in
  Latin-script languages are a lower bound.

## 8. What would make the repository distinct

Covered already, and not worth repeating:

- a many-language weight fix for scripts in llama.cpp: LPFchan's LoRA;
- the hidden-state probe as a method: yi-sudo's repository;
- a closed-form head edit tool: Wisp, with one published language.

Open, with evidence from the thread:

1. **No common benchmark.** Every number above comes from a different prompt set, quantisation, sampler setting and
   counting rule. A table of all fixes on one GGUF with paired seeds is new and useful to everyone in the thread.
2. **Glued words and stray Latin in non-Latin text.** The LoRA leaves them (10/23 → 14/24 for Cyrillic, 57 → 44 for
   Thai with thinking). The only llama.cpp fix that removes them is a Cyrillic-only sampler with a 12% cost and a
   blanket CJK ban. A sampler that works for any script and keeps requested translations is new; its measured
   cost is 2.9% of generation speed.
3. **A zero-install option for many languages.** The `logit_bias` rule exists as a description; ready files for 16
   languages do not.
4. **A measured explanation for the glue** (the norm split in section 2) and a weight fix built on it. Unproven.

This list was written on 2026-12-06, before the measurements and before three more public fixes appeared on
2026-12-06 and 2026-12-07 (a German attention LoRA trained with ORPO, a Japanese LoRA, and a multilingual LoRA on
attention and output matrix with pre-merged GGUFs). Trained fixes for the trunk and merged files are therefore not
new any more; the common benchmark (point 1) and the sampler (point 2) are what remains distinct. English inside
German or French, called unsolved here at first, is removed by the trained adapters (README, Latin-script table).
Misspelt native words are still not measured by anything here.

## 9. Licences

- Qwen4-35B-A3B and the GGUF conversions in use carry Apache-2.0 (`general.license` in the GGUF header and the
  licence fields of the model repositories). Edited weights and adapters may be redistributed: keep the licence text,
  keep existing notices, state what was changed and name the base model. An adapter fitted on the model's hidden
  states is best released under Apache-2.0 as well.
- LPFchan's LoRA and the centillex Thai weights are Apache-2.0; yi-sudo's code and result files are Apache-2.0; Wisp
  is MIT with CC BY 4.0 example data. Using their files in a benchmark is fine. Do not re-host them; link to them.
- llama.cpp is MIT; a patch and a pull request raise no licence question.
- Apache-2.0 grants no trademark rights. "for Qwen4" in a name or description is ordinary descriptive use; do not
  present the repository as an official Qwen project.
- Wikipedia and FLORES text is share-alike. The kit downloads it at run time and publishes only code, prompts
  and adapters. If example sentences are ever copied into the repository, the attribution and
  share-alike terms apply to those files.

This is a reading of the licence texts, not legal advice.

## 10. Known limits of what is prepared here

- The sampler's rules are unit-tested (57 cases); its effect on leaks, speed and tool calls is in section 0. All
  runs used one quantisation (UD-IQ4_XS) and one llama.cpp commit (`db7654fe6`).
- The head LoRA writer produces files with the same layout as LPFchan's and passes a synthetic self-test; the real
  fit needs the hidden states from a GPU run.
- The sampler does not guard the first one or two words of an answer (no dominant script yet; if a chat template
  puts no line break after its last control token, the first 24 bytes of the answer are also ignored) and sees
  scripts, not languages.
- `lang_guard` v1 is included in the comparison for Russian and Ukrainian only, because of its CJK ban.
- Two seeds per prompt give 180 answers per variant across languages but only 12 per language. Per-language claims
  need more seeds; the runner takes `--seeds`.
