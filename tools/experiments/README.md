# Head profiles that were tried and not shipped

Every profile here was fitted with `tools/fit_head_lora.py` and measured with langleak-bench (main set as development, then held-back sets). None of them is released. The shipped profile is `tools/groups_latinhan.json`.

| profile | what it was | why it was not shipped |
|---|---|---|
| `groups_ru.json` | a Russian-only head | Russian 3 -> 0 on a held-back set, but the other languages 48 -> 65 leaky answers: it lowered other scripts' letters (lesson 1 of the README) |
| `groups_nohant.json`, `groups_nohant_zh.json` | first general heads, every column lowering every other script | lowered each language's own text by the sum of the other detectors; a capitalised English word became cheaper than Cyrillic |
| `groups_nohant_zh_b2.json` | the same with a softer capitalised-word tier | failed its held-back final: Russian 3 -> 11 (capitalised English), Traditional Chinese 6 -> 11, p 0.40 |
| `groups_nohant_zh_c3.json` | b2 with a stronger capitalised tier | a brand-heavy Russian control looped on brand names during development |
| `groups_spec_el.json`, `groups_spec_th.json`, `groups_spec_he.json` | one-language heads touching only Latin and Han | development only; dropped when the project stopped making fixes |
| `groups_latinhan_v3.json` | the shipped profile with a weaker Han tier, a resized Chinese bonus and a rule for camelCase identifiers | tested on the held-back set next to the shipped file, with equal counts; it failed one development rule (Traditional Chinese worse than the shipped profile), so it was the report-only arm; it also missed one limit set before its runs (kanji candidates 1.30 below free tokens, limit 1.0) |

Some of these profiles were fitted with `--neg-weight` (an asymmetric refit of the detectors). That refit moved every detector's mean up and was one cause of the failures; the shipped head uses plain ridge.
