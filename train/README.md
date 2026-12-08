# Training a trunk adapter

The sampler and the head LoRA in this repository act on scripts. They cannot fix an English word inside a German
sentence or a misspelt native word, because nothing about the script is wrong there. This folder holds the route that
can: a small LoRA on the trunk, trained with a preference loss on pairs of "answer with a slip" and "the same answer
with the slip corrected". The recipe follows the German ORPO follow-up in
[QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) and extends it to many languages.

The detector and the benchmark scripts (`eval/...`) live in [langleak-bench](https://github.com/baguvics/langleak-bench).
`make_pairs.py` finds a checkout of it next to this repository (`benchlink.py`); `train_orpo.py` does not need it.

Status: the pair builder runs on a 16 GB GPU. The training script was run on rented GPUs (2026-12-06, RTX PRO 6000
Blackwell 96 GB; 2026-12-07, L40S 48 GB; 2026-12-07 UTC, A100 80 GB; Unsloth 2026.12.3 from the main branch,
transformers 5.26.0); the memory and time figures under Sizes are from the first runs. One run over 715 pairs takes
about 11 minutes after a 25-minute model download; the run over 1,025 pairs took 33 minutes.

Three adapters came out of this folder, and the sections follow them in order:

| Build | Pairs (trained on / held out) | Section | Published as |
|---|---|---|---|
| preview adapter | 715 (677 / 38) | 4 | the preview files of 2026-12-07 |
| second adapter | 608 (575 / 33) | 5 | not published as a file; its pairs and all its answers are |
| adapter v1.0 | 1,085 (1,025 / 60) | 7 | version 1.0 |

The recipe is the same in all three: rank 16, `beta` 0.1, two epochs, learning rate 2e-4, seed 3407, at most 1,536
tokens per pair. Only the pairs change.

## 1. Build pairs (local, llama.cpp)

```
python -X utf8 train/make_pairs.py translate --gpu-free   # 60 instructions x 16 languages, translated by the model
python -X utf8 train/make_pairs.py generate  --gpu-free   # stock answers at the model card's sampling settings
python -X utf8 train/make_pairs.py correct   --gpu-free   # the model replaces only the slips
python -X utf8 train/make_pairs.py stats
```

`--limit N` runs a sample spread over the languages. `generate --seeds K` writes K answers per prompt when one answer
per prompt gives too few pairs. `--parallel N` sends N requests at a time. A pair is kept when the corrected answer is
clean by `eval/detect.py`, ended normally and is 90–100% identical to the original (compared by words, or by
characters for Thai, Japanese and Chinese, which do not separate words with spaces). A translated instruction is kept
when it is clean, one line, of plausible length and keeps every number of the English original. No evaluation
prompt is used here, but topics can coincide: see section 5. `--instructions FILE --dir DIR --code-aware` builds the
pairs from requests for code (section 7).
`generate` also saves `data/train/prompt_check.json`: one prompt as llama.cpp renders it, for the check in step 2.

## 2. Train (rented GPU)

```
export HF_HOME=/workspace/hf        # in every shell: the 106 GiB download must land on the big disk, once
export PIP_BREAK_SYSTEM_PACKAGES=1  # where the system Python is externally managed: the GGUF export calls pip
bash pod_setup.sh download
python train_orpo.py check --pairs pairs.jsonl --template-check prompt_check.json --out run   # tokenizer and data only
python train_orpo.py smoke --pairs pairs.jsonl --template-check prompt_check.json --out run
python train_orpo.py train --pairs pairs.jsonl --template-check prompt_check.json --out run
```

Only `train_orpo.py`, `pairs_lib.py`, `pod_setup.sh` and the two data files are needed on the machine.

Before renting anything: `python train/test_pairs_lib.py` (no dependencies) and `python train/test_train_orpo.py`
(needs torch, a CPU build is enough) run the data path, the loss and the training loop on a toy model.

`smoke` takes minutes and stops with a message when something is off:

| Check | Why |
|---|---|
| library versions, GPU, RAM, free disk | the base model is 106 GiB on disk |
| chat template rendering equals llama.cpp's | training must see the prompt the way inference does |
| list of modules LoRA would train, and their size | the reference recipe has 16.3 M parameters at r=16 with experts frozen |
| NLL of a few corrected answers | the model's own text must be cheap to predict; if not, tokenisation is wrong |
| one forward and backward pass on the longest pair | peak VRAM and RAM, and an upper estimate of the training time |
| export of the untrained adapter (PEFT and GGUF) | the GGUF export is the fragile part; an untrained adapter changes nothing, so `--lora` loading can be tested at once |

Loss: NLL of the corrected answer plus `beta` times the ORPO odds-ratio term. The odds-ratio term compares the mean
log-probability of the corrected and of the original tokens only where the two answers differ. An answer with two
slips far apart has two differing stretches; the identical text between them is left out of the term (the reference
recipe takes one span from the first to the last differing token, which is the same thing for an answer with one slip).
Pairs longer than `--max-len` tokens are dropped rather than truncated.
A fixed 5% of the pairs (at least 16) is held out; the log reports how often the model prefers the corrected tokens
before and after each epoch.

Outputs in `run/`: `log.jsonl`, `adapter-epochN/` (PEFT safetensors) and `adapter-epochN-gguf/*.gguf` for
`llama-server --lora`.

## 3. Evaluate (local)

Put the path of the GGUF into `local.json` as `lora_orpo` and run `eval/run_eval.py --variants lora_orpo,lora_orpo+script_guard`.
`eval/try_lora.py` is a two-minute check before that: an untrained adapter must change no answer, a trained one must.

## 4. First results (2026-12-06)

Pairs, built on a 16 GB GPU at about 160 tokens per second (three requests at a time):

| | Count |
|---|---:|
| translated instructions (60 × 16 languages), usable | 943 of 960 |
| stock answers | 1,837 (one per prompt, four per prompt for de, fr, es, hu, tr) |
| answers with a slip | 978 |
| pairs kept | 715 |
| corrections rejected | 158 (still not clean, or less than 90% identical) |

Pairs per language: de 86, hu 88, tr 59, fr 48, ar 47, ru 46, uk 44, es 39, ko 39, he 38, hi 38, ja 37, el 34, th 31,
zh-Hant 25, zh 16. The Latin-script languages got extra answers because one answer per prompt gave only 37 pairs
with an English slip.

Held-out pairs (not trained on): mean NLL of the corrected answer, how often the corrected tokens are more likely
than the original ones over the differing stretches, and at the first differing token.

| Run | Pairs train / held out | Epoch | NLL | Stretch win | First-token win |
|---|---|---|---:|---:|---:|
| before training | 677 / 38 | | 0.788 | 0.789 | 0.500 |
| `beta` 0.1 | 677 / 38 | 1 | 0.689 | 0.947 | 0.711 |
| `beta` 0.1 (**the adapter evaluated below**) | 677 / 38 | 2 | 0.682 | 0.947 | 0.711 |
| `beta` 0.1, four epochs | 677 / 38 | 3 | 0.701 | 0.921 | 0.658 |
| `beta` 0.1, four epochs | 677 / 38 | 4 | 0.706 | 0.895 | 0.711 |
| `beta` 0 (NLL only) | 677 / 38 | 2 | 0.680 | 0.921 | 0.632 |
| before training | 458 / 24 | | 0.809 | 0.792 | 0.458 |
| `beta` 0.1, two seeds | 458 / 24 | 2 | 0.705, 0.706 | 0.917, 0.917 | 0.708, 0.750 |
| `beta` 0 (NLL only), two seeds | 458 / 24 | 2 | 0.698, 0.699 | 0.917, 0.917 | 0.625, 0.667 |

With 24 or 38 held-out pairs one pair is 3 to 4 points, so only "before" against "after" is a clear difference here.
More than two epochs make the held-out NLL worse.

The benchmark (langleak-bench) judges the answers (180 answers, same seeds for every variant):

| Adapter | Answers with a leak | Fixed / broken vs stock | Controls passed |
|---|---:|---:|---:|
| none (stock) | 89 | | 62/62 |
| 715 pairs, `beta` 0.1, epoch 2 (the preview adapter) | 21 | 70 / 2 | 60/62 |
| 715 pairs, `beta` 0 (NLL only), epoch 2 | 45 | 55 / 11 | 62/62 |
| 482 pairs, `beta` 0.1, epoch 2 | 30 | 63 / 4 | 62/62 |
| 482 pairs, `beta` 0 (NLL only), epoch 2 | 37 | 59 / 7 | 62/62 |

The controls are counted with the parse check that langleak-bench added on 2026-12-08: a control that asks for
code passes only when its Python parses. In the first release this table said 62/62 in every row. The preview
adapter fails two (a Russian and a Thai answer with `for i в диапазоне(2, n):` and `for i ใน range(n):`); section 7
is about that defect.

With the preference term the adapter leaks less in both pairs of runs. On 715 pairs the two adapters differ on 40
answers: 32 leak only without the term, 8 only with it; by prompt, 28 prompts leak less with the term and 7 more
(exact sign test p = 5e-4). On 482 pairs it is 21 against 14 answers and 19 against 14 prompts (p = 0.49). Each cell is one training run, so the size of the effect is uncertain; the direction is the same. The
held-out table above does not show the difference at all.

Loaded unmerged with `--lora`, the adapter costs 7.7% of generation speed (`eval/bench_speed.py --lora`, speculative
decoding on).

## 5. Second pair set and retraining (2026-12-07)

A review of the first pair set found three problems, and `train/repair_pairs.py` fixes them from the rules in
`train/pair_fixes.json`:

- **Names rewritten as slips.** The pair builder treated a capitalised Latin word between two native words as a slip,
  so some pairs taught the model to write a brand or an acronym in the script of the answer ("YouTube", "Tandem",
  "LED", "FOMO"). Every pair with a lost name was read; in 13 pairs (15 stretches) the original name is put back into
  the corrected answer.
- **A slip in a request itself.** One translated request carried an English word that passed the filter (Spanish,
  "una town medieval"); it is corrected in its three pairs. Single Greek letters used as symbols (wavelength, micro,
  pi) that a correction had removed are put back.
- **Topics shared with the evaluation.** `train/topic_overlap.py` embeds every training request and every evaluation
  prompt with BAAI/bge-m3 and reports the highest cosine similarity per training instruction. Ten of the 60
  instructions are dropped: seven at or above 0.70 and three more by hand between 0.58 and 0.63 (advice on falling
  asleep, what inflation is, how vaccines work and others). The highest similarity that is kept is 0.69 to a
  development prompt and 0.66 to a prompt of the sealed test set.

| | Count |
|---|---:|
| pairs in | 715 |
| dropped for topic overlap | 107 |
| pairs out | 608 (575 trained on, 33 held out), sha256 `a5db4f96…5d8f071` |

Pairs per language: hu 78, de 74, tr 52, fr 41, ru 38, uk 37, ar 37, es 35, ko 34, he 33, hi 33, ja 31, el 29, th 22,
zh-Hant 20, zh 14.

The same recipe (rank 16, `beta` 0.1, two epochs, learning rate 2e-4, seed 3407) on one 48 GB GPU (L40S):

| | Value |
|---|---|
| steps | 1,150, about 1 s each; 21 minutes with two exports and three held-out passes |
| VRAM | 36.4 GiB peak |
| RAM | 42.8 GiB process size |
| held-out NLL | 0.796 before, 0.690 after epoch 1, 0.690 after epoch 2 |
| stretch win | 0.818 before, 0.939 after both epochs |
| first-token win | 0.545 before, 0.636 and 0.667 |

Before this run started, the test prompts (`eval/prompts_sealed.json` of langleak-bench, published there with their
one scored run; until then only the sha256 `f00ca4300ed225ca6387ecdf50a068881c9c94c4f78cd4a629025ef91b1c95f8`), the
detector and the pair file were hashed,
and the rule for choosing between the preview and the second adapter was written down: the choice is made on the
development sets, and the sealed set is generated and scored once.

Outcome: on the sealed set the two adapters do not differ (39 of 270 answers with a leak each; 10 each with
LPFchan's LoRA v3.1 on top), and on the development sets neither is ahead. The retraining removed the known flaws of
the pairs and did not lower the leak count. Both adapters share the defect that section 7 repairs. The second
adapter was not published as a file; every answer it gave is in the results of langleak-bench.

## 6. What the pairs correct, and checks for the next pair build

`train/pair_report.py` (CPU only) runs the detector on both answers of every pair and counts what the correction
removed. One pair can hold several kinds, so the columns do not add up to the number of pairs. This section is about
the first two pair sets. The 477 pairs that the third set adds are of another kind (section 7) and were checked by
the rules given there, not by this report.

| Kind of correction | First set, 715 pairs: pairs / fragments | Second set, 608 pairs: pairs / fragments |
|---|---:|---:|
| CJK character in a language that does not use it | 429 / 1,765 | 361 / 1,486 |
| letter of another foreign script | 78 / 389 | 67 / 339 |
| word glued from two scripts | 365 / 524 | 312 / 441 |
| Latin-script word inside text in another script | 293 / 800 | 248 / 647 |
| English word inside text in a Latin-script language | 138 / 191 | 127 / 179 |

Pairs of the first set by language (the second set has the same proportions):

| Language | Pairs | CJK character | Other script | Glued word | Latin word | English word |
|---|---:|---:|---:|---:|---:|---:|
| ru | 46 | 19 | 0 | 19 | 37 | |
| uk | 44 | 20 | 0 | 28 | 28 | |
| de | 86 | 56 | 4 | 54 | | 42 |
| fr | 48 | 27 | 3 | 21 | | 21 |
| es | 39 | 21 | 6 | 20 | | 15 |
| hu | 88 | 63 | 11 | 58 | | 40 |
| tr | 59 | 43 | 4 | 36 | | 20 |
| el | 34 | 23 | 14 | 29 | 32 | |
| ar | 47 | 19 | 4 | 19 | 36 | |
| he | 38 | 18 | 6 | 20 | 20 | |
| hi | 38 | 15 | 11 | 11 | 25 | |
| th | 31 | 26 | 10 | 22 | 28 | |
| ko | 39 | 34 | 4 | 28 | 20 | |
| ja | 37 | 23 | 1 | 0 | 34 | |
| zh | 16 | 0 | 0 | 0 | 16 | |
| zh-Hant | 25 | 22 | 0 | 0 | 17 | |

Chinese is the thinnest part of the data: 16 pairs (14 in the second set), and every one of them corrects a
Latin-script word, because a Chinese character is not a slip there.

**A correction changes more than the reported slips.** In 386 of the 715 pairs (326 of the 608) at least one changed
stretch lies more than two words away from everything the detector reported. The report sorts these stretches into
classes:

| Change away from a reported slip | First set: Latin-script languages / others | Second set: Latin-script languages / others |
|---|---:|---:|
| capitalised Latin word replaced by native text | 0 / 89 | 0 / 68 |
| lower-case Latin word replaced by native text | 0 / 14 | 0 / 12 |
| Latin word in brackets after the native term deleted | 0 / 4 | 0 / 0 |
| a word replaced by one with a similar spelling | 439 / 98 | 404 / 78 |
| a word replaced by a different word | 325 / 21 | 296 / 17 |
| words removed | 49 / 20 | 40 / 13 |
| words added | 17 / 10 | 16 / 9 |
| punctuation or digits | 6 / 0 | 6 / 0 |

All 68 stretches of the first class in the second set were read (47 pairs): they are English common words written
with a capital letter ("Changing", "Lamp", "Risk", "Budget"), which are slips. No brand name written in the script
of the answer is left. Borderline: a company name replaced by the company's own Korean spelling (one pair), and
English terms in brackets replaced by native text (four pairs). The other classes were read only in samples. There
"similar spelling" is a misspelt or glued native word put right, and "a different word" in the Latin-script languages
is mostly an English word that the detector did not report; in Ukrainian it is often a Russian word. So the number of
these changes is not a number of bad pairs, and a rule "reject a pair that changes anything but the reported slip"
would throw away more than half of the pairs, most of them good.

**Checks.** Three rules mark a pair as one that teaches the wrong thing:

| Check | Rule | First set | Second set | What the hits are |
|---|---|---:|---:|---|
| name | `pairs_lib.lost_names()`: a product name, a CamelCase word or an abbreviation was dropped or rewritten | 31 | 18 | First set: 4 belong to instructions that the second set drops, 9 are cleared by the repairs of section 5, and one repaired pair is still reported (a glued "CoworkingSpaces" that now becomes "Coworking-Spaces"). All 18 hits of the second set were read: shouted English words and glued fragments ("DAYS", "NEEDS") that the correction was right to replace |
| dropped | one changed stretch lost more than 30 characters, white space not counted | 3 | 3 | Greek: two lines of a dialogue deleted together with the slip inside them (102 characters). Korean: an English sentence deleted and not translated (46). Hungarian: an English clause replaced by one word (31). All three are still in the second set |
| gloss | a Latin-script term in brackets after the native term was deleted | 2 | 0 | Arabic: "(Inflation)", "(CPI)", "(Standby)". A gloss is not a slip. Both pairs belong to instructions that the second set drops |
| any of the three | | 34 | 21 | |

The limit of 30 characters was set after looking at the first set, so it is fitted to this data: the largest
deletion of a pair is under 10 characters in 643 pairs, 10 to 19 in 64, 20 to 29 in 5, and 31, 46 and 102 in the
three pairs above. The pair builder's own rule (the corrected answer is 90–100% identical to the original) lets all
three through, because the answers are long.

`python -X utf8 train/pair_report.py PAIRS --write FILE` writes the pairs that pass the three checks (681 of 715, 587
of 608). The name check also discards good pairs (18 of 608); the alternative is to read its hits and list the
repairs, as `pair_fixes.json` does. No adapter was trained on a file filtered this way, so what the three remaining
pairs with deleted text cost the second adapter is not measured.

## 7. Third pair set: requests for code (2026-12-08, adapter v1.0)

**The defect.** The first two pair sets hold no code at all. None of the 60 instructions asks for a program, a
command, a file name or a formula, and the 17 fenced blocks in the 715 pairs are text diagrams without a language
tag. So the adapters never saw Latin text that belongs inside an answer in another script. Asked for a Python
function in Russian or Thai, both sometimes wrote a keyword or a built-in in the language of the answer:
`for i в диапазоне(n):`, `for i ใน range(n):`. The second adapter, which was run on more code requests, did the
same in Greek and Ukrainian (`για ψηφίο σε ψηφία:`) and named functions in the script of the answer more often.
The unchanged model does not translate keywords. The control check of the first release did not notice, because such an answer still holds `def `
and `return`; langleak-bench now parses the code (`eval/code_check.py`).

**New requests.** `train/instructions_code.json` holds 58 instructions, numbered from 1000, whose correct answer
contains Latin text that must stay as it is: programs in Python, JavaScript, SQL, Bash, C and Java, an HTML page
and a CSS rule, terminal commands, file names, a web and an e-mail address, formulas and units. None of them is a
task of an evaluation file.

**Two kinds of pairs** (`train/code_pairs.py`; `python train/test_code_pairs.py` runs its tests without a GPU):

- *Synthetic.* The chosen text is an answer of the unchanged model whose code is sound and whose prose is clean.
  The rejected text is the same answer with one to three code words written in the language of the answer, the way
  the adapters did it (`in`, `range`, `if` most often), or with a function renamed to a word of the request, or
  both. "Sound" means: every block fenced as Python parses (`ast.parse`; nothing is executed), and a block in
  another known language has no letter outside ASCII except in comments and strings. A rejected text that still
  passes this check is not used. The rule for clean prose is strict: an answer with any Latin word that the
  detector counts is left out, because those words are a mix of real terms (`key`, `string`, `gzip`) and real
  slips.
- *Slip in the text around code.* An answer with sound code and a slip of script in its prose goes through the
  correction stage of section 1 with `--code-aware`: the corrected answer is kept only when every code span is
  byte-for-byte the same and no Latin word of the original is lost.

```
MP="python -X utf8 train/make_pairs.py"
OPT="--gpu-free --instructions train/instructions_code.json --code-aware --dir data/train3"
$MP translate $OPT
python -X utf8 train/topic_overlap.py --pairs data/train3/prompts.jsonl --instructions train/instructions_code.json \
    --eval eval/prompts.json eval/prompts_hard.json eval/prompts_code.json eval/prompts_sealed2.json \
    --out data/train3/topic_overlap.json            # needs BAAI/bge-m3; eval/ is the folder of langleak-bench
python -X utf8 train/drop_prompts.py data/train3/prompts.jsonl 1002   # the instruction the topic check removed
$MP generate $OPT
$MP generate $OPT --seeds 4 --langs el,hi          # more answers where one seed gave under 12 pairs
$MP generate $OPT --seeds 2 --langs th,ko,zh-Hant
$MP correct  $OPT
python -X utf8 train/code_pairs.py synth --dir data/train3 --instructions train/instructions_code.json
python -X utf8 train/code_pairs.py merge --dir data/train3 --base data/train/pairs_v2.jsonl --out data/train3/pairs_v3.jsonl
```

On the rented machine these stages ran with `--parallel 16` against stock llama.cpp `db7654fe6`. The pair builder
requests the `script_guard` sampler in the correction stage when the settings file names a patched build; that
machine had none, so the 178 corrections of this set were generated without it (those of the first two pair sets
were generated with it). With `--code-aware` a corrected answer counts as clean when no slip of script is left; a Latin word does not
count against it.

| | Count |
|---|---:|
| instructions x languages | 928, of which 919 translations were usable |
| requests after the topic check | 903 (one instruction dropped, see below) |
| answers of the unchanged model | 1,406 (903 with one seed, 503 from the extra seeds), 1,200 tokens at most |
| synthetic pairs | 299: 267 with code words, 17 with a renamed function, 15 with both |
| answers with sound code and a slip in the prose | 307, of which 178 corrections were kept and 129 rejected |
| new pairs | 477 |
| pairs of the third set | 1,085: the 608 of the second set unchanged, then the 477; sha256 as trained `262c9905…ec239737`, as published `e7aefdce…4a2ed150` |

New pairs per language: el 53, ko 52, zh-Hant 48, hi 43, th 34, tr 27, ar 26, ru 26, uk 26, he 24, de 23, ja 23,
hu 20, es 19, zh 18, fr 15. With one seed Greek had 5 synthetic pairs and Hindi 4, and Greek and Thai are two of
the languages where the defect was seen, so these languages got more answers; the rule "more seeds under 12 pairs"
was applied after seeing only the counts per language, before any pair was read. The file is
`data/train/pairs_v3.jsonl` in this repository; the new rows carry a field `kind` (`synthetic_keyword`,
`synthetic_name`, `synthetic_both`, `slip_in_code_answer`). The published file differs from the one the adapter
was trained on in one pair (Hebrew, instruction 1023): after training, three sample e-mail addresses at a real mail
provider, which the model wrote into a table of customers, were rewritten to `example.com`, the same way in the
rejected and the chosen text.

Checked on all 477 new pairs: every chosen text passes the code check, every rejected text of a synthetic pair
fails it, and in every slip pair the fenced code is identical on both sides (the two texts are at least 95.9% the
same, 99.5% in the middle). The identifiers on the chosen side are whatever the unchanged model wrote, including
transliterated ones (`einai_pritos`). So the pairs do not teach English names; they teach that code holds no other
script. In a few slip pairs the corrector also replaced a native word by another native word; the identity rule
keeps such changes small.

**Topics shared with the evaluation.** Measured right after the translation and before any answer existed, with
the rules written down first. Against the evaluation prompts that are not code controls (the main set, the hard
controls, the second sealed set) the highest similarity is 0.66; nothing reaches the threshold of 0.70 from section
5. Against the code controls the threshold cannot be read the same way, because two requests of the form "write a
Python function that ..." are close by wording alone: two evaluation code prompts with different tasks reach 0.83.
So the rule there was: above 0.83, dropped; between 0.70 and 0.83, read and kept only if it asks for a different
program than the control it is closest to. No instruction is above 0.83. Seventeen lie in between:

| Instruction | Similarity | Closest code control | Decision |
|---|---:|---|---|
| 1002 largest and smallest number of a list | 0.786 | development set: second largest number | **dropped**: a solution of the control contains this program |
| 1018 JavaScript: sum of an array | 0.778 | development set: sum of the digits of a number | kept |
| 1014 greatest common divisor | 0.769 | development set: second largest number | kept |
| 1015 binary search | 0.769 | development set: second largest number | kept |
| 1020 JavaScript: does an array hold a value twice | 0.766 | second sealed set: anagrams | kept |
| 1032 C: swap two numbers with pointers | 0.752 | development set: reverse the words | kept |
| 1006 remove repeated elements | 0.746 | development set: reverse the words | kept |
| 1001 count how often each word occurs | 0.745 | development set: reverse the words | kept |
| 1000 palindrome | 0.739 | second sealed set: anagrams | kept |
| 1013 merge two sorted lists | 0.738 | development set: second largest number | kept |
| 1031 C: sum of an array | 0.737 | development set: sum of the digits of a number | kept |
| 1017 even numbers of a list | 0.734 | development set: sum of the digits of a number | kept |
| 1004 prime number | 0.725 | second sealed set: anagrams | kept |
| 1012 count the vowels | 0.723 | main set: Fibonacci | kept |
| 1009 average of a list | 0.711 | development set: sum of the digits of a number | kept |
| 1034 Java: is a number even | 0.708 | second sealed set: anagrams | kept |
| 1019 JavaScript: capital first letters | 0.703 | development set: reverse the words | kept |

The sixteen that were kept are different programs, but they are the same kind of task as the controls: short
functions over strings and lists. Word counting (1001) and the "longest word" control of the second sealed set both
split a sentence into words. So the code controls test whether the adapter keeps code intact on tasks of the kind
it was trained on, not on a kind of code it never saw.

**Training.** The pairs were built and the adapter trained on one rented 80 GB GPU (A100), with every library
version held to the run of section 5 and the full-precision model at revision `849378c8` (the one before the MTP
update of 2026-12-07):

| | Value |
|---|---|
| pairs | 1,025 trained on, 60 held out (45 prompts); none dropped by the 1,536-token limit (longest 1,273 tokens) |
| time | 33 minutes for two epochs with two exports and three held-out passes |
| VRAM / RAM | 36.4 GiB peak / 42.9 GiB process size |
| mean loss of the chosen texts | 0.502 in epoch 1, 0.456 in epoch 2 |
| held-out NLL | 0.647 before, 0.562 after epoch 1, 0.554 after epoch 2 |
| stretch win | 0.771 before, 0.938 after both epochs |
| first-token win | 0.625 before, 0.771 and 0.729 |

The split is by prompt, and every prompt that section 5 held out is held out again. The held-out numbers are over
the first 48 of the 60 held-out pairs (34 of the first group and 14 new ones), so they are not over the same pairs
as the numbers of section 5 and cannot be compared with them.

**What it changed** (langleak-bench, results page of Qwen4-35B-A3B): on the development code set (28 requests, three
seeds) 82 of 84 answers pass the code check with adapter v1.0, 75 with the second adapter and 84 with the
unchanged model; together with LPFchan's LoRA v3.1 it is 78 against 68, and on the second sealed set 39 of 39
against 27 of 39. So the defect is far rarer and not gone. The leak counts did not improve over the second
adapter: in the pair with LPFchan's LoRA v3.1, adapter v1.0 has 18 of 270 answers with a leak on the second sealed
set against 11 (p by prompt 0.12). The results page has every table.

**Three things that cost time on the rented machine:**

- *A network volume reads slowly once files are cold.* A server start that took 35 seconds right after the download
  took 3.5 minutes half an hour later, and the n-gram table then ran at 2 tokens per second. Keep the GGUF files
  and the 33 shards of the full-precision model on the machine's own disk or its memory disk (and compare the
  checksums after copying), not on the network volume.
- *Loading the model offline.* With `HF_HUB_OFFLINE=1` the load needs the small package
  `kernels-community/activation` in the cache: load the model once online (the `smoke` stage does), then go
  offline. A snapshot downloaded by commit hash has no `refs/main`; `pod_setup.sh` writes one, so that the model
  loads by name.
- *The GGUF export calls `pip install`.* On an image whose system Python is marked as externally managed this
  fails unless `PIP_BREAK_SYSTEM_PACKAGES=1` is set in the shell that runs `train_orpo.py`. `pod_setup.sh` sets it
  only for itself.

To build pairs on such a machine and not locally, take the GGUF files from revision `85a51187d937` of
`unsloth/Qwen4-35B-A3B-GGUF`: the first file of UD-IQ4_XS was replaced there on 2026-12-07, and the answers behind
these pairs come from the older one.

## Sizes

| | Value | Source |
|---|---|---|
| base model download | 105.9 GiB, 33 safetensors shards, BF16 | Hugging Face API, 2026-12-06 |
| parameters | 56.8 B including a 20 B n-gram table and a 2 B MTP module | model card |
| trainable | 16.3 M at r=16 | reference recipe; 16.25 M by the shapes of the attention and Gated DeltaNet projections of the 40 layers; checked by `smoke` |
| VRAM | 19.8 GiB after the load, 26.5 GiB for one step on the longest pair (1,273 tokens), 36.4 GiB peak over a run | measured, `log.jsonl` of the runs |
| RAM | process size grows to 43 GiB during the first epoch and stays there | measured |
| model load | 21–22 s in three of the seven training runs, 130–139 s in the other four (cache on a network disk) | measured |
| training time | 0.43 s per pair: 2 epochs over 677 pairs with two exports and three held-out passes take 11 minutes | measured |
| reference | about 75 min for 606 pairs, hardware not stated | reference recipe |

Unsloth packs the expert weights into 4 bits itself (they are stacked 3-D parameters, which plain bitsandbytes leaves
in 16 bits: 60 GiB) and keeps the 38 GiB n-gram table off the GPU. `train/model_sizes.py` estimates a plain
bitsandbytes load from the safetensors headers; its 63 GiB does not apply to the Unsloth route. A 48 GB GPU is
enough for this recipe: the retraining of section 5 ran on one (peak 36.4 GiB), and the run of section 7 had the
same peak with 1,025 pairs.

Unsloth's automatic module selection (`finetune_attention_modules=True, finetune_mlp_modules=False`) also selected
expert weights and hyper-connections here: 955 M trainable parameters instead of 16.3 M. `train_orpo.py` therefore
passes the module names explicitly (`--target-names`), and `smoke` stops when the count differs from the reference.

Unsloth must be newer than its tag of 2026-12-04: the GGUF export of a LoRA for this architecture needs
[unslothai/unsloth#21389](https://github.com/unslothai/unsloth/pull/21389). `pod_setup.sh` installs the commits of
the last two runs and their versions of peft and bitsandbytes (set `UNSLOTH_REV=main ZOO_REV=main MODEL_REV=main
PEFT=peft BNB=bitsandbytes` for the newest ones);
the runs of sections 5 and 7 used unsloth `a7a2a7e74726290efaa8d704ef40b19f0466d9bb` and unsloth_zoo
`808ceba2ab65b5a5609f4447dfff351b594bd6d4` (the versions the log prints: unsloth 2026.12.3, transformers 5.26.0,
peft 0.22.0, bitsandbytes 0.50.2, torch 2.15.0+cu132).
