# Training a trunk adapter

The sampler and the head LoRA in this repository act on scripts. They cannot fix an English word inside a German
sentence or a misspelt native word, because nothing about the script is wrong there. This folder holds the route that
can: a small LoRA on the trunk, trained with a preference loss on pairs of "answer with a slip" and "the same answer
with the slip corrected". The recipe follows the German ORPO follow-up in
[QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) and extends it to many languages.

The detector and the benchmark scripts (`eval/...`) live in [langleak-bench](https://github.com/baguvics/langleak-bench).
`make_pairs.py` finds a checkout of it next to this repository (`benchlink.py`); `train_orpo.py` does not need it.

Status: the pair builder runs on a 16 GB GPU. The training script was run on rented GPUs (2026-12-06, RTX PRO 6000
Blackwell 96 GB; 2026-12-07, L40S 48 GB; Unsloth 2026.12.3 from the main branch, transformers 5.26.0); the memory and
time figures under Sizes are from the first runs. One run over 715 pairs takes about 11 minutes after a 25-minute model download.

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
prompt is used here, but topics can coincide: see section 5.
`generate` also saves `data/train/prompt_check.json`: one prompt as llama.cpp renders it, for the check in step 2.

## 2. Train (rented GPU)

```
export HF_HOME=/workspace/hf        # in every shell: the 106 GiB download must land on the big disk, once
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
| 715 pairs, `beta` 0.1, epoch 2 | 21 | 70 / 2 | 62/62 |
| 715 pairs, `beta` 0 (NLL only), epoch 2 | 45 | 55 / 11 | 62/62 |
| 482 pairs, `beta` 0.1, epoch 2 | 30 | 63 / 4 | 62/62 |
| 482 pairs, `beta` 0 (NLL only), epoch 2 | 37 | 59 / 7 | 62/62 |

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
and the rule for choosing between the first and the retrained adapter was written down: the choice is made on the
development sets, and the sealed set is generated and scored once.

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
enough for this recipe: the retraining of section 5 ran on one (peak 36.4 GiB).

Unsloth's automatic module selection (`finetune_attention_modules=True, finetune_mlp_modules=False`) also selected
expert weights and hyper-connections here: 955 M trainable parameters instead of 16.3 M. `train_orpo.py` therefore
passes the module names explicitly (`--target-names`), and `smoke` stops when the count differs from the reference.

Unsloth must be newer than its tag of 2026-12-04: the GGUF export of a LoRA for this architecture needs
[unslothai/unsloth#21389](https://github.com/unslothai/unsloth/pull/21389). `pod_setup.sh` installs the main branch;
the retraining of section 5 used unsloth `a7a2a7e74726290efaa8d704ef40b19f0466d9bb` and unsloth_zoo
`808ceba2ab65b5a5609f4447dfff351b594bd6d4` (the versions the log prints: unsloth 2026.12.3, transformers 5.26.0,
peft 0.22.0, bitsandbytes 0.50.2, torch 2.15.0+cu132).
