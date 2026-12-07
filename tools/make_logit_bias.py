"""Write per-language logit_bias files for a stock llama-server (no patch, no weight change).

  python -X utf8 tools/make_logit_bias.py                 # all languages of the eval -> data/logit_bias/<lang>.json
  python -X utf8 tools/make_logit_bias.py --langs el,ru --latin-penalty 4

The rule is the one JVrachnis posted in QwenLM/Qwen4#15 for Greek, made generic:
  1. ban every token that contains a letter of a script the language does not use (Latin is never banned);
  2. for languages that are not written in Latin, lower every token with a Latin letter and no digit by
     --latin-penalty logits (default 4). A plain ban of foreign scripts alone only moves the leak to English.
For Japanese only tokens with a Han character outside JIS X 0208 are banned, for Traditional Chinese only tokens
with a Simplified-only character. Partial UTF-8 pieces are banned when their lead byte cannot start the language's
own scripts.

The file is a request fragment: {"logit_bias": {"<token id>": bias, ...}}. Merge it into the body of
/v1/chat/completions (run_eval.py does that for the 'logit_bias' variant). It is static: it does not know about code
blocks or requested translations, so the controls show what it breaks.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402

CJK = {"han", "kana", "hangul"}


def bias_for(lang, infos, raws, types, latin_penalty):
    L = lfcore.LANGS[lang]
    native = set(L["native"])
    out = {}
    n_ban = n_pen = 0
    for i, (info, raw, ty) in enumerate(zip(infos, raws, types)):
        if ty in (3, 4):
            continue
        sc = info["scripts"]
        if not sc:
            continue
        ban = False
        if not info["complete"]:
            lead = lfcore.utf8_lead_script(raw)
            ban = bool(lead) and not (lead & (native | {"latin"}))
        else:
            for s in sc:
                if s in native and s != "han":
                    continue
                if s == "latin":
                    continue
                if s == "han":
                    if "han" in native and not any(lfcore.script_of(c) == "han" and lfcore.han_is_leak(c, L["han"]) for c in info["text"]):
                        continue
                ban = True
                break
        if ban:
            out[str(i)] = -100
            n_ban += 1
        elif latin_penalty and "latin" not in native and "latin" in sc and not info["has_digit"]:
            out[str(i)] = -float(latin_penalty)
            n_pen += 1
    return out, n_ban, n_pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--langs", default="")
    ap.add_argument("--latin-penalty", type=float, default=4.0)
    a = ap.parse_args()
    cfg = lfcore.load_local(a.local)
    raws, types = lfcore.read_vocab(lfcore.gguf_reader(cfg))
    infos = [lfcore.token_info(t) for t in raws]
    langs = [x for x in a.langs.split(",") if x] or [k for k in lfcore.LANGS if k != "en"]
    d = os.path.join(lfcore.ROOT, "data", "logit_bias")
    os.makedirs(d, exist_ok=True)
    for lang in langs:
        out, n_ban, n_pen = bias_for(lang, infos, raws, types, a.latin_penalty)
        with open(os.path.join(d, f"{lang}.json"), "w", encoding="utf8") as f:
            json.dump({"logit_bias": out}, f)
        print(f"{lang:8s} banned {n_ban:6d}  penalised {n_pen:6d}  of {len(raws)}")


if __name__ == "__main__":
    main()
