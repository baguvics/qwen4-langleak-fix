"""Build training pairs with the local model: (prompt, answer with a slip, the same answer with the slip corrected).

  python -X utf8 train/make_pairs.py translate --gpu-free   # instructions.json -> data/train/prompts.jsonl
  python -X utf8 train/make_pairs.py generate  --gpu-free   # stock answers      -> data/train/answers.jsonl
  python -X utf8 train/make_pairs.py correct   --gpu-free   # minimal fixes      -> data/train/pairs.jsonl
  python -X utf8 train/make_pairs.py stats

This follows the recipe of the German ORPO follow-up in QwenLM/Qwen4#15: the stock model answers at the model card's
sampling settings, the detector finds the slips, and the model itself rewrites the answer changing only the slips.
A pair is kept when the corrected text is clean by the same detector, stays at least 90% identical to the
original, so a preference loss can focus on the few tokens that differ, and has lost no name (pairs_lib.lost_names:
a correction that rewrites "YouTube" or "LED" would teach the model to avoid names). The detector that selects the
pairs is the one that later scores the adapter; the README says what that means for the results.
`train/repair_pairs.py` applies the hand-reviewed fixes of `train/pair_fixes.json` to an existing pairs file.

Nothing is started without --gpu-free. Every stage appends to its file and skips what is already there.
`--attach URL` uses a llama-server that is already running (a rented machine) and starts none.
`--instructions FILE --dir DIR --code-aware` builds the second group of pairs, from requests for code, commands, file
names and formulas (train/instructions_code.json; rules in train/code_pairs.py): only script slips are sent to the
correction, and a correction is kept only if it leaves every code span and every Latin word as it was.
`--parallel N` (generate, correct) sends N requests at a time to N server slots that share the context window.
The evaluation prompts in eval/prompts.json are not used here.
"""
import argparse
import contextlib
import difflib
import json
import os
import re
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import detect  # noqa: E402
import lfcore  # noqa: E402
import lfserver  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_pairs  # noqa: E402
import pairs_lib  # noqa: E402

OUT = os.path.join(ROOT, "data", "train")
CARD = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0)
TARGETS = [k for k in lfcore.LANGS if k != "en"]


def chat(base, prompt, max_tokens, seed, sampling, extra=None):
    body = dict(stream=False, cache_prompt=False, seed=seed, max_tokens=max_tokens,
                chat_template_kwargs={"enable_thinking": False}, messages=[{"role": "user", "content": prompt}])
    body.update(sampling)
    body.update(extra or {})
    r = lfserver.post(base + "/v1/chat/completions", body)
    ch = r["choices"][0]
    return (ch["message"].get("content") or "").strip(), ch.get("finish_reason"), (r.get("timings") or {}).get("predicted_n")


def pooled(todo, work, n):
    """Yield (item, work(item)) in the order of `todo`, with n requests in flight at a time."""
    if n <= 1:
        for r in todo:
            yield r, work(r)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(n) as ex:
        yield from zip(todo, ex.map(work, todo))


def server(cfg, name, log, a):
    if a.parallel <= 1:
        return lfserver.Server(cfg, name, log_path=os.path.join(OUT, log))
    return lfserver.Server(cfg, name, extra_args=["-np", str(a.parallel)], drop_args=("-np",),
                           log_path=os.path.join(OUT, log))


@contextlib.contextmanager
def serve(cfg, name, log, a, slots=True):
    """The address of a server: the one given with --attach, or one started here and stopped afterwards."""
    if a.attach:
        yield a.attach.rstrip("/")
    elif slots:
        with server(cfg, name, log, a) as base:
            yield base
    else:
        with lfserver.Server(cfg, name, log_path=os.path.join(OUT, log)) as base:
            yield base


def instructions(a):
    """(list of English instructions, number of the first one)."""
    with open(a.instructions or os.path.join(ROOT, "train", "instructions.json"), encoding="utf8") as f:
        d = json.load(f)
    return d["instructions"], int(d.get("offset", 0))


SCRIPT_SLIPS = ("cjk", "other", "glued")


def script_slips(an):
    return {k: an[k] for k in SCRIPT_SLIPS if an.get(k)}


def read(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def leaks(lang, text, prompt=""):
    a = detect.analyse(lang, text, prompt)
    return a, detect.summarise(lang, a)[0]


def native_share(lang, text):
    counts = lfcore.scripts_in(text)
    total = sum(counts.values()) or 1
    return sum(counts.get(s, 0) for s in lfcore.LANGS[lang]["native"]) / total


def guard_server(cfg):
    return "guard" if os.path.exists(cfg["servers"].get("guard", "")) else "clean"


def cmd_translate(cfg, a):
    ins, first = instructions(a)
    ins = {first + i: text for i, text in enumerate(ins)}
    done = {(r["lang"], r["n"]) for r in read("prompts.jsonl")}
    todo = [(lang, n) for lang in TARGETS for n in ins if (lang, n) not in done]
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)][:a.limit]   # spread over the languages
    if not todo:
        return print("prompts: already complete")
    srv = "clean" if a.attach else guard_server(cfg)
    with serve(cfg, srv, "translate.server.log", a) as base, \
            open(os.path.join(OUT, "prompts.jsonl"), "a", encoding="utf8") as f:
        def work(item):
            lang, n = item
            name = lfcore.LANGS[lang]["name"]
            ask = (f"Translate the following instruction into {name}. Output only the translation, with no quotation marks "
                   f"and no comments.\n\n{ins[n]}")
            for attempt, temp in enumerate((0.2, 0.5, 0.7)):
                text, fin, _ = chat(base, ask, 300, zlib.crc32(f"{lang}{n}{attempt or ''}".encode()),
                                    dict(temperature=temp, top_p=0.9), {"script_guard": True} if srv == "guard" else None)
                ok = translation_ok(lang, ins[n], text, fin, a.code_aware)
                if ok:
                    break
            return text, ok, attempt
        kept = 0
        for i, ((lang, n), (text, ok, attempt)) in enumerate(pooled(todo, work, a.parallel), 1):
            f.write(json.dumps(dict(lang=lang, n=n, prompt=text, ok=ok, attempt=attempt), ensure_ascii=False) + "\n")
            f.flush()
            kept += ok
            print(f"   {i}/{len(todo)} kept {kept}", end="\r")
    print()


def translation_ok(lang, source, text, finish, keep_source_words=False):
    """A usable translated instruction: clean, one line, not an answer to the instruction, numbers kept.

    keep_source_words: the instruction names commands, file names, formulas or a programming language. Those stay
    Latin in a correct translation, so every Latin word that the English instruction has is taken out before the
    translation is looked at (a translation that only repeats the English text is then empty, and fails)."""
    full = text
    if keep_source_words:
        for w in sorted(set(re.findall(r"[A-Za-z][A-Za-z0-9]*", source)), key=len, reverse=True):
            text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])", " ", text)
        if "latin" in lfcore.LANGS[lang]["native"]:
            text = full       # a Latin-script language shares words with English: judge the whole text
    _, bad = leaks(lang, text, source if keep_source_words else "")
    ok = finish == "stop" and not bad and 10 < len(full) < 600 and "\n" not in full.strip()
    dense = lang in ("ko", "ja", "zh", "zh-Hant")                         # fewer characters per word than English
    ok = ok and len(full) <= (1.0 if dense else 2.2) * len(source) + 30   # longer means it answered instead of translating
    ok = ok and all(num in full for num in re.findall(r"\d+", source))   # "about 150 words" must stay 150
    if "latin" not in lfcore.LANGS[lang]["native"]:
        return ok and native_share(lang, text) > 0.85
    return ok and full.split()[:3] != source.split()[:3]                  # not simply repeated in English


def save_prompt_check(base, user):
    """The prompt exactly as llama.cpp renders it with thinking off; train_orpo.py compares its own rendering with it."""
    try:
        r = lfserver.post(base + "/apply-template", dict(messages=[{"role": "user", "content": user}],
                                                         chat_template_kwargs={"enable_thinking": False}))
        with open(os.path.join(OUT, "prompt_check.json"), "w", encoding="utf8") as f:
            json.dump(dict(user=user, prompt=r["prompt"]), f, ensure_ascii=False, indent=1)
    except Exception as e:  # noqa: BLE001
        print("   could not save prompt_check.json:", e)


def cmd_generate(cfg, a):
    only = set(a.langs.split(",")) if a.langs else None
    prompts = [r for r in read("prompts.jsonl") if r["ok"] and (only is None or r["lang"] in only)]
    done = {(r["lang"], r["n"], r.get("seed", 0)) for r in read(a.answers)}
    todo = [dict(r, seed=s) for s in range(a.seeds) for r in prompts if (r["lang"], r["n"], s) not in done]
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)][:a.limit]   # spread over the languages
    if not todo:
        return print("answers: already complete")
    with serve(cfg, "clean", "generate.server.log", a) as base, \
            open(os.path.join(OUT, a.answers), "a", encoding="utf8") as f:
        save_prompt_check(base, todo[0]["prompt"])

        def work(r):
            seed = zlib.crc32(f"a{r['lang']}{r['n']}{r['seed'] or ''}".encode())
            return chat(base, r["prompt"], 1200, seed, CARD)
        n_leak, n_all, t0 = 0, 0, time.time()
        for i, (r, (text, fin, n_tok)) in enumerate(pooled(todo, work, a.parallel), 1):
            an, bad = leaks(r["lang"], text, r["prompt"])
            n_leak += bad
            n_all += n_tok or 0
            f.write(json.dumps(dict(lang=r["lang"], n=r["n"], seed=r["seed"], prompt=r["prompt"], text=text, finish=fin, n_tokens=n_tok,
                                    leak=bad, fragments={k: v[:12] for k, v in an.items() if v}), ensure_ascii=False) + "\n")
            f.flush()
            print(f"   {i}/{len(todo)} with a slip: {n_leak}", end="\r")
        spent = max(1.0, time.time() - t0)
        print(f"\n   {n_all} tokens in {spent:.0f} s: {n_all / spent:.1f} tokens per second overall")


def units(lang, text):
    """Words, or characters for the languages that write without spaces."""
    if lang in ("th", "ja", "zh", "zh-Hant"):
        return [ch for ch in text if not ch.isspace()]
    return text.split()


def similarity(lang, a, b):
    return difflib.SequenceMatcher(None, units(lang, a), units(lang, b), autojunk=False).ratio()


def fragment_list(an):
    out = []
    for key in ("glued", "latin_mid", "latin_lower", "english"):
        for w in an.get(key, []):
            if w not in out:
                out.append(w)
    chars = "".join(dict.fromkeys(an.get("cjk", []) + an.get("other", [])))
    if chars:
        out.append(chars)
    return out[:20]


def usable(pair):
    return (pair["finish"] == "stop" and pair["clean"] and 0.90 <= pair["ratio"] < 1.0 and not pair["lost_names"]
            and not pair.get("code_kept"))


def cmd_correct(cfg, a):
    answers = [r for r in read("answers.jsonl") if r["leak"] and r["finish"] == "stop"]
    if a.code_aware:
        # only answers whose code is sound and that have a slip of script outside it; Latin words are never "slips" here
        answers = [r for r in answers if code_pairs.legit(r["text"])[0] and script_slips(leaks(r["lang"], r["text"], r["prompt"])[0])]
    key = lambda r: (r["lang"], r["n"], r.get("seed", 0))  # noqa: E731
    done = {key(r) for r in read("pairs.jsonl")} | {key(r) for r in read("rejected_pairs.jsonl")}
    todo = [r for r in answers if key(r) not in done]
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)][:a.limit]   # spread over the languages
    if not todo:
        return print("pairs: already complete")
    srv = "clean" if a.attach else guard_server(cfg)
    extra = {"script_guard": True} if srv == "guard" else None
    with serve(cfg, srv, "correct.server.log", a) as base, \
            open(os.path.join(OUT, "pairs.jsonl"), "a", encoding="utf8") as f, \
            open(os.path.join(OUT, "rejected_pairs.jsonl"), "a", encoding="utf8") as fr:
        def work(r):
            lang, name = r["lang"], lfcore.LANGS[r["lang"]]["name"]
            an, _ = leaks(lang, r["text"], r["prompt"])
            frags = fragment_list(script_slips(an) if a.code_aware else an)
            ask = (f"The following {name} text contains words or characters from other languages that slipped in by mistake: "
                   f"{', '.join(frags)}. Rewrite the text and replace only those slips with the correct {name} words. "
                   f"Names of products, companies, people and places, abbreviations, units and formula symbols are not "
                   f"slips: leave them as they are. "
                   + ("Everything inside code blocks and inline code, and every command, file name, web address and "
                      "formula, must be copied exactly as it is. " if a.code_aware else "") +
                   f"Keep every other word, the formatting and the line breaks exactly as they are. Output only the corrected "
                   f"text.\n\n{r['text']}")
            best = None
            for attempt, sampling in enumerate((dict(temperature=0), dict(temperature=0.4, top_p=0.9))):
                text, fin, _ = chat(base, ask, int((r["n_tokens"] or 900) * 1.3) + 80, 1000 + attempt, sampling, extra)
                an2, bad = leaks(lang, text, r["prompt"])
                ratio = similarity(lang, r["text"], text)
                best = dict(lang=lang, n=r["n"], seed=r.get("seed", 0), prompt=r["prompt"], rejected=r["text"], chosen=text, fragments=frags,
                            ratio=round(ratio, 4), clean=not bad, finish=fin, attempt=attempt,
                            lost_names=pairs_lib.lost_names(r["text"], text))
                if a.code_aware:
                    best["clean"] = not script_slips(an2)
                    best["kind"] = "slip_in_code_answer"
                    best["code_kept"] = code_pairs.keep_code(r["text"], text) + code_pairs.legit(text)[1]
                if usable(best):
                    break
            return best
        kept = 0
        for i, (r, best) in enumerate(pooled(todo, work, a.parallel), 1):
            ok = usable(best)
            (f if ok else fr).write(json.dumps(best, ensure_ascii=False) + "\n")
            f.flush()
            fr.flush()
            kept += ok
            print(f"   {i}/{len(todo)} pairs kept: {kept}", end="\r")
    print()


def cmd_stats(cfg, a):
    from collections import Counter
    pr, an, pa, rj = read("prompts.jsonl"), read("answers.jsonl"), read("pairs.jsonl"), read("rejected_pairs.jsonl")
    print(f"prompts {len(pr)} (usable {sum(r['ok'] for r in pr)}), answers {len(an)} (with a slip {sum(r['leak'] for r in an)}), "
          f"pairs {len(pa)}, rejected corrections {len(rj)}")
    by = Counter(r["lang"] for r in pa)
    leak = Counter(r["lang"] for r in an if r["leak"])
    tot = Counter(r["lang"] for r in an)
    for lang in TARGETS:
        print(f"  {lang:8s} answers {tot[lang]:3d}  with a slip {leak[lang]:3d}  pairs {by[lang]:3d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["translate", "generate", "correct", "stats"])
    ap.add_argument("--gpu-free", action="store_true", help="required for the stages that start llama-server")
    ap.add_argument("--limit", type=int, default=0, help="process at most N items (for a trial run)")
    ap.add_argument("--seeds", type=int, default=1, help="generate: answers per prompt (more seeds give more pairs)")
    ap.add_argument("--langs", help="generate: only these languages, comma separated (extra seeds where pairs are few)")
    ap.add_argument("--parallel", type=int, default=1, choices=range(1, 17), metavar="N",
                    help="generate, correct: requests at a time (1 to 4 on a 16 GB GPU)")
    ap.add_argument("--dir", help="work directory instead of data/train (for a trial run)")
    ap.add_argument("--local")
    ap.add_argument("--attach", help="address of a running llama-server, for example http://127.0.0.1:8080; none is started")
    ap.add_argument("--instructions", help="instructions file instead of train/instructions.json")
    ap.add_argument("--answers", default="answers.jsonl", help="generate: file name for the answers inside the work directory")
    ap.add_argument("--code-aware", action="store_true",
                    help="requests for code and other Latin text that must stay: see train/code_pairs.py")
    a = ap.parse_args()
    cfg = {} if a.attach and a.stage != "stats" else lfcore.load_local(a.local)
    if a.dir:
        global OUT
        OUT = os.path.abspath(a.dir)
    os.makedirs(OUT, exist_ok=True)
    if a.stage != "stats" and not a.gpu_free and not a.attach:
        sys.exit("this stage starts llama-server: pass --gpu-free when the GPU is free for it")
    {"translate": cmd_translate, "generate": cmd_generate, "correct": cmd_correct, "stats": cmd_stats}[a.stage](cfg, a)


if __name__ == "__main__":
    main()
