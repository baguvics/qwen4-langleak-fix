"""Training pairs for "legitimate Latin": answers whose code, commands, file names and formulas must stay as they are.

  python -X utf8 train/code_pairs.py check  FILE.jsonl            # how many answers of a file pass legit()
  python -X utf8 train/code_pairs.py synth  --dir data/train3     # answers.jsonl -> pairs_synth.jsonl
  python -X utf8 train/code_pairs.py repair --dir data/train3     # adapter_answers.jsonl -> pairs_repaired.jsonl
  python -X utf8 train/code_pairs.py merge  --dir data/train3 --base data/train/pairs_v2.jsonl --out data/train3/pairs_v3.jsonl

Why: the first two adapters were trained on pairs without a single line of code (train/README.md, section 6). On
requests for code in a non-Latin language they sometimes write a keyword, a built-in or a function name in the
language of the answer: "for i в диапазоне(n):" for "for i in range(n):". The pairs built here show the model both
versions of one answer and say which one is right.

  legit(text)   every block fenced as python parses (ast.parse; nothing is executed), and in every fenced block
                with a known language tag there is no letter outside ASCII except in comments and string literals
                (HTML: except in the text between tags)
  synth         chosen = an answer of the unchanged model that passes legit() and whose prose is clean; rejected =
                the same answer with one to three code words written in the language of the answer, the way the
                adapters really did it ("in", "range", "if" most often), or with a function renamed to a word of
                the request, or both. Marked kind=synthetic_keyword / synthetic_name / synthetic_both. A rejected text that still passes
                legit() is not used.
  repair        rejected = an answer of an adapter that fails legit(); chosen = that answer with the translated
                code words put back by the same word lists, kept only when it then passes. Marked
                kind=adapter_failure.
  merge         the pairs of the first group unchanged, then the new ones; reports counts by kind and language.

The slip pairs of the new requests come from `make_pairs.py correct --code-aware`, which uses keep_code() below:
code spans are byte-identical in both texts and no Latin word of the original is lost.
"""
import argparse
import ast
import collections
import json
import os
import random
import re
import sys
import unicodedata
import warnings
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
SPAN = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)           # the same spans eval/detect.py leaves out
ASCII_WORD = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])")
LATIN_TOKEN = re.compile(r"(?<![^\W_])[A-Za-z][A-Za-z0-9]*(?![^\W_])")   # a Latin word that touches no other letter

HASH = ("python", "py", "python3", "bash", "sh", "shell", "zsh", "console", "ruby", "rb", "yaml", "yml", "r", "perl",
        "powershell", "ps1", "dockerfile", "makefile", "toml", "ini")
SLASH = ("javascript", "js", "typescript", "ts", "jsx", "tsx", "java", "c", "cpp", "c++", "h", "csharp", "cs", "go",
         "rust", "php", "kotlin", "swift", "css", "scss", "json", "jsonc")
DASH = ("sql", "mysql", "postgresql", "sqlite", "plsql", "lua", "haskell")
MARKUP = ("html", "xml", "svg", "vue")
KNOWN = HASH + SLASH + DASH + MARKUP


def tag_of(info):
    return (info.strip().split() or [""])[0].lower()


def fenced(text):
    """[(tag, body, start of body, end of body)] for every closed fenced block."""
    return [(tag_of(m.group(1)), m.group(2), m.start(2), m.end(2)) for m in FENCE.finditer(text or "")]


def bare(tag, body):
    """The code with comments and string literals blanked out (same length, so positions stay valid)."""
    out = list(body)

    def blank(a, b):
        for i in range(a, b):
            if out[i] != "\n":
                out[i] = " "

    if tag in MARKUP:
        # text between tags is ordinary text; inside a tag, attribute values are strings
        i, n = 0, len(body)
        while i < n:
            if body.startswith("<!--", i):
                j = body.find("-->", i)
                j = n if j < 0 else j + 3
                blank(i, j)
                i = j
            elif body[i] == "<":
                j = body.find(">", i)
                j = n if j < 0 else j + 1
                for m in re.finditer(r"\"[^\"]*\"|'[^']*'", body[i:j]):
                    blank(i + m.start(), i + m.end())
                i = j
            else:
                j = body.find("<", i)
                j = n if j < 0 else j
                blank(i, j)
                i = j
        return "".join(out)
    line = "#" if tag in HASH else "--" if tag in DASH else "//"
    block = tag in SLASH or tag in DASH
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        if body.startswith(line, i) and not (line == "#" and i > 0 and body[i - 1] in "$\\{"):
            j = body.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif block and body.startswith("/*", i):
            j = body.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif tag in ("python", "py", "python3") and (body.startswith('"""', i) or body.startswith("'''", i)):
            q = body[i:i + 3]
            j = body.find(q, i + 3)
            j = n if j < 0 else j + 3
            blank(i, j)
            i = j
        elif ch in "\"'`":
            j = i + 1
            while j < n and body[j] != ch and body[j] != "\n":
                j += 2 if body[j] == "\\" else 1
            j = min(n, j + 1)
            blank(i, j)
            i = j
        else:
            i += 1
    return "".join(out)


def letter(ch):
    return ord(ch) > 127 and unicodedata.category(ch)[0] in "LM"


def legit(text):
    """(passes, reasons). Blocks without a known language tag (text diagrams, plain output) are not looked at."""
    why = []
    for tag, body, _, _ in fenced(text):
        if tag in ("python", "py", "python3"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ast.parse(body)
            except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
                why.append(f"python block does not parse: {str(e)[:60]}")
        if tag in KNOWN:
            code = bare(tag, body)
            odd = "".join(ch for ch in code if letter(ch))
            if odd:
                line = next(ln for ln in code.split("\n") if any(letter(ch) for ch in ln))
                why.append(f"{tag}: letters outside ASCII in code: {line.strip()[:60]}")
    return not why, why


def has_code(text):
    return any(tag in KNOWN for tag, _, _, _ in fenced(text))


def code_vocabulary(text):
    """Lower-cased ASCII words of every code span (fenced or inline) of an answer."""
    return {w.lower() for span in SPAN.findall(text or "") for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", span)}


def prose_slips(analysis, text, also=(), latin=True):
    """The detector's fragments, without Latin words that the answer's own code spans hold (identifiers named in the
    prose are not slips) or that `also` holds (the words of the English instruction: a command it names stays Latin).
    `analysis` is detect.analyse(lang, text, prompt). latin=False leaves only the slips of script."""
    vocab = code_vocabulary(text) | {w.lower() for w in also}
    if not latin:
        analysis = {k: v for k, v in analysis.items() if k not in ("latin_mid", "latin_lower", "english")}
    out = {}
    for key, frags in analysis.items():
        if key in ("latin_mid", "latin_lower", "english"):
            frags = [w for w in frags if w.lower() not in vocab]
        if frags:
            out[key] = frags
    return out


def keep_code(rejected, chosen):
    """Reasons why a correction may not be used: it touched a code span or lost a Latin word. Empty list = fine."""
    why = []
    if SPAN.findall(rejected) != SPAN.findall(chosen):
        why.append("a code span changed")
    lost = collections.Counter(LATIN_TOKEN.findall(SPAN.sub(" ", rejected))) - collections.Counter(LATIN_TOKEN.findall(SPAN.sub(" ", chosen)))
    if lost:
        why.append("Latin words lost: " + ", ".join(sorted(lost))[:80])
    return why


# ---- how the adapters wrote code words, by language ------------------------------------------------------------------
# Lower-case, the form the word has in a sentence ("в диапазоне"), because that is what the failing answers show.
ORDER = ["in", "range", "if", "else", "for", "while", "return", "not", "and", "or", "print", "len", "True", "False",
         "None", "function", "echo"]
SEEN = {"in": 5, "range": 5, "if": 3}      # weight of the words that the failing answers really show
WORDS = {
    "ru": "в диапазоне если иначе для пока вернуть не и или печать длина Истина Ложь Ничего функция эхо",
    "uk": "в діапазоні якщо інакше для поки повернути не і або друк довжина Істина Хиба Нічого функція ехо",
    "de": "- Bereich wenn sonst für solange zurückgeben nicht und oder drucken Länge Wahr Falsch Nichts Funktion -",
    "fr": "dans plage si sinon pour pendant retourner non et ou afficher longueur Vrai Faux Rien fonction écho",
    "es": "en rango si sino para mientras devolver no y o imprimir longitud Verdadero Falso Nada función eco",
    "hu": "- tartomány ha különben minden amíg vissza nem és vagy kiír hossz Igaz Hamis Semmi függvény visszhang",
    "tr": "içinde aralık eğer değilse için iken döndür değil ve veya yazdır uzunluk Doğru Yanlış Hiçbiri fonksiyon yankı",
    "el": "σε εύρος αν αλλιώς για ενώ επιστροφή όχι και ή εκτύπωση μήκος Αληθές Ψευδές Κανένα συνάρτηση ηχώ",
    "ar": "في نطاق إذا وإلا لكل طالما إرجاع ليس و أو اطبع طول صحيح خطأ لا_شيء دالة صدى",
    "he": "בתוך טווח אם אחרת עבור כל_עוד החזר לא וגם או הדפס אורך אמת שקר כלום פונקציה הד",
    "hi": "में सीमा अगर अन्यथा हेतु जबकि वापस नहीं और या छापो लंबाई सत्य असत्य शून्य फ़ंक्शन प्रतिध्वनि",
    "th": "ใน ช่วง ถ้า มิฉะนั้น สำหรับ ขณะที่ คืนค่า ไม่ และ หรือ พิมพ์ ความยาว จริง เท็จ ไม่มี ฟังก์ชัน สะท้อน",
    "ko": "안에 범위 만약 아니면 반복 동안 반환 아님 그리고 또는 출력 길이 참 거짓 없음 함수 메아리",
    "ja": "内 範囲 もし それ以外 繰り返し 間 返す ではない かつ または 表示 長さ 真 偽 なし 関数 エコー",
    "zh": "在 范围 如果 否则 对于 当 返回 非 和 或 打印 长度 真 假 无 函数 回显",
    "zh-Hant": "在 範圍 如果 否則 對於 當 返回 非 和 或 列印 長度 真 假 無 函式 回顯",
}
assert all(len(s.split()) == len(ORDER) for s in WORDS.values()), "one word per entry of ORDER in every language"
WORDS = {lang: {en: w for en, w in zip(ORDER, s.split()) if w != "-"} for lang, s in WORDS.items()}
LATIN_NATIVE = ("de", "fr", "es", "hu", "tr", "en")
NO_SPACES = ("th", "ja", "zh", "zh-Hant")


def code_words(text):
    """[(start, end, word)] of ASCII words in the code of known-language fenced blocks, outside comments and strings."""
    out = []
    for tag, body, start, _ in fenced(text):
        if tag in KNOWN and tag not in MARKUP:
            for m in ASCII_WORD.finditer(bare(tag, body)):
                out.append((start + m.start(), start + m.end(), m.group(0)))
    return out


def function_names(text):
    names = []
    for _, body, _, _ in fenced(text):
        names += re.findall(r"\b(?:def|function)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", body)
    return list(dict.fromkeys(n for n in names if len(n) > 2 and not n.startswith("__")))


def native_word(lang, prompt):
    """A word of the request to name a function after, as the adapters did ("def фибоначчи"); None when there is none."""
    if lang in LATIN_NATIVE or lang in NO_SPACES:
        return None
    words = [w for w in re.findall(r"[^\W\d_]+", prompt) if not w.isascii() and len(w) >= 6]
    return max(words, key=len).lower() if words else None


def corrupt(lang, prompt, text, key):
    """(rejected, kind, changes) for a legit answer, or None. Deterministic for a given key."""
    for attempt in range(6):     # a draw can give a text that still passes (a renamed constant parses): draw again
        got = _corrupt(lang, prompt, text, random.Random(zlib.crc32(f"{key}:{attempt}".encode())))
        if got:
            return got
    return None


def _corrupt(lang, prompt, text, rng):
    table = WORDS.get(lang, {})
    cands = [(a, b, w) for a, b, w in code_words(text) if w in table]
    names = function_names(text)
    word = native_word(lang, prompt)
    plan = []
    if cands and (not (names and word) or rng.random() < 0.75):
        k = rng.choices((1, 2, 3), (50, 35, 15))[0]
        pool = list(cands)
        while pool and len(plan) < k:
            pick = rng.choices(pool, [SEEN.get(w, 1) for _, _, w in pool])[0]
            pool.remove(pick)
            plan.append((pick[0], pick[1], table[pick[2]], pick[2]))
        kind = "synthetic_keyword"
        if names and word and rng.random() < 0.3:      # the failing answers often show both in one block
            name = rng.choice(names)
            taken = {(a, b) for a, b, _, _ in plan}
            plan += [(a, b, word, w) for a, b, w in code_words(text) if w == name and (a, b) not in taken]
            kind = "synthetic_both"
    elif names and word:
        name = rng.choice(names)
        plan = [(a, b, word, w) for a, b, w in code_words(text) if w == name]
        kind = "synthetic_name"
    if not plan:
        return None
    out = text
    for a, b, new, _ in sorted(plan, reverse=True):
        out = out[:a] + new + out[b:]
    if legit(out)[0]:        # a Latin-script language can give a text that still passes: not usable
        return None
    return out, kind, [f"{old}->{new}" for _, _, new, old in sorted(plan)]


def restore(lang, text):
    """An adapter's answer with translated code words put back, or None when nothing was found or it still fails."""
    back = {w: en for en, w in WORDS.get(lang, {}).items()}
    out, changes, shift = text, [], 0
    for tag, body, start, _ in fenced(text):
        if tag not in KNOWN or tag in MARKUP:
            continue
        code = bare(tag, body)
        for m in re.finditer(r"[^\W\d][\w]*(?:[^\x00-\x7f]+[\w]*)*", code):
            w = m.group(0)
            if w.isascii():
                continue
            en = back.get(w) or back.get(w.lower())
            if en:
                a, b = start + m.start() + shift, start + m.end() + shift
                out = out[:a] + en + out[b:]
                shift += len(en) - len(w)
                changes.append(f"{w}->{en}")
    if not changes or not legit(out)[0]:
        return None
    return out, changes


# ---- stages ----------------------------------------------------------------------------------------------------------

def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, "w", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def detector():
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import benchlink  # noqa: F401
    import detect
    return detect


def ratio(lang, a, b):
    import difflib
    units = (lambda t: [ch for ch in t if not ch.isspace()]) if lang in NO_SPACES else str.split
    return round(difflib.SequenceMatcher(None, units(a), units(b), autojunk=False).ratio(), 4)


def cmd_check(a):
    for path in a.files:
        rows = read(path)
        field = "text" if rows and "text" in rows[0] else "chosen"
        n = code = ok = 0
        why = collections.Counter()
        for r in rows:
            n += 1
            if has_code(r[field]):
                code += 1
                good, reasons = legit(r[field])
                ok += good
                for x in reasons:
                    why[x.split(":")[0]] += 1
        print(f"{path}: {n} answers, {code} with code in a known language, {ok} of them pass; failures: {dict(why)}")


def source_words(a):
    """{request number: Latin words of its English instruction}"""
    if not a.instructions:
        return {}
    with open(a.instructions, encoding="utf8") as f:
        d = json.load(f)
    return {int(d.get("offset", 0)) + i: re.findall(r"[A-Za-z][A-Za-z0-9]*", t) for i, t in enumerate(d["instructions"])}


def cmd_synth(a):
    detect = detector()
    src = source_words(a)
    rows, kept, stats = read(os.path.join(a.dir, "answers.jsonl")), [], collections.Counter()
    unclean = collections.Counter()
    for r in rows:
        text, lang = r["text"], r["lang"]
        if r.get("finish") != "stop":
            stats["not finished"] += 1
        elif not has_code(text):
            stats["no code block in a known language"] += 1
        elif not legit(text)[0]:
            stats["the unchanged model's answer fails the check itself"] += 1
        elif prose_slips(detect.analyse(lang, text, r["prompt"]), text, src.get(r["n"], ()), not a.loose):
            stats["prose not clean"] += 1
            for k, v in prose_slips(detect.analyse(lang, text, r["prompt"]), text, src.get(r["n"], ())).items():
                unclean[k] += 1
                if a.show and stats["prose not clean"] <= a.show:
                    print(f"   not clean: {lang} n={r['n']} {k}: {v[:8]}")
        else:
            got = corrupt(lang, r["prompt"], text, f"{lang}:{r['n']}:{r.get('seed', 0)}")
            if not got:
                stats["no code word to change"] += 1
                continue
            rejected, kind, changes = got
            stats[kind] += 1
            kept.append(dict(lang=lang, n=r["n"], seed=r.get("seed", 0), prompt=r["prompt"], rejected=rejected, chosen=text,
                             fragments=changes, ratio=ratio(lang, rejected, text), clean=True, finish="stop", kind=kind))
    write(os.path.join(a.dir, "pairs_synth.jsonl"), kept)
    print(f"answers {len(rows)}, synthetic pairs {len(kept)}: {dict(stats)}")
    print("answers that are not clean, by the detector's column:", dict(unclean))
    print("by language:", dict(sorted(collections.Counter(r["lang"] for r in kept).items())))


def cmd_repair(a):
    detect = detector()
    rows, kept, stats = read(os.path.join(a.dir, "adapter_answers.jsonl")), [], collections.Counter()
    for r in rows:
        text, lang = r["text"], r["lang"]
        if r.get("finish") != "stop" or not has_code(text):
            stats["not finished or no code"] += 1
        elif legit(text)[0]:
            stats["passes: nothing to repair"] += 1
        else:
            got = restore(lang, text)
            if not got:
                stats["fails, and the word lists do not repair it"] += 1
                continue
            chosen, changes = got
            if prose_slips(detect.analyse(lang, chosen, r["prompt"]), chosen, source_words(a).get(r["n"], ()), not a.loose):
                stats["repaired, but the prose is not clean"] += 1
                continue
            stats["adapter_failure"] += 1
            kept.append(dict(lang=lang, n=r["n"], seed=r.get("seed", 0), prompt=r["prompt"], rejected=text, chosen=chosen,
                             fragments=changes, ratio=ratio(lang, text, chosen), clean=True, finish="stop", kind="adapter_failure"))
    write(os.path.join(a.dir, "pairs_repaired.jsonl"), kept)
    print(f"adapter answers {len(rows)}, repaired pairs {len(kept)}: {dict(stats)}")


def cmd_merge(a):
    base = read(a.base)
    new = []
    for name, kind in (("pairs.jsonl", "slip_in_code_answer"), ("pairs_synth.jsonl", None), ("pairs_repaired.jsonl", None)):
        for r in read(os.path.join(a.dir, name)):
            r.setdefault("kind", kind)
            new.append(r)
    # one pair per answer: a real failure before a slip pair before a synthetic one
    rank = {"adapter_failure": 0, "slip_in_code_answer": 1}
    best = {}
    for r in sorted(new, key=lambda r: rank.get(r["kind"], 2)):
        best.setdefault((r["lang"], r["n"], r.get("seed", 0), r["kind"].startswith("synthetic")), r)
    new = sorted(best.values(), key=lambda r: (r["lang"], r["n"], r.get("seed", 0), r["kind"]))
    clash = {(r["lang"], r["n"]) for r in base} & {(r["lang"], r["n"]) for r in new}
    if clash:
        sys.exit(f"request numbers collide between the two groups: {sorted(clash)[:5]}")
    bad = [r for r in new if not legit(r["chosen"])[0] or r["chosen"] == r["rejected"]]
    if bad:
        sys.exit(f"{len(bad)} new pairs have a chosen text that fails the check or equals the rejected one")
    write(a.out, base + new)
    print(f"{a.out}: {len(base)} pairs of the first group + {len(new)} new = {len(base) + len(new)}")
    print("new by kind:", dict(collections.Counter(r["kind"] for r in new)))
    print("new by language:", dict(sorted(collections.Counter(r["lang"] for r in new).items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "synth", "repair", "merge"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dir", default=os.path.join(ROOT, "data", "train3"))
    ap.add_argument("--base", default=os.path.join(ROOT, "data", "train", "pairs_v2.jsonl"))
    ap.add_argument("--out")
    ap.add_argument("--instructions", help="synth, repair: the instructions file; its Latin words are not slips in an answer")
    ap.add_argument("--loose", action="store_true", help="synth, repair: only slips of script make the prose unclean")
    ap.add_argument("--show", type=int, default=0, help="synth: print what the detector found in the first N unclean answers")
    a = ap.parse_args()
    if a.stage == "merge" and not a.out:
        sys.exit("--out is required")
    {"check": cmd_check, "synth": cmd_synth, "repair": cmd_repair, "merge": cmd_merge}[a.stage](a)


if __name__ == "__main__":
    main()
