"""What the training pairs teach: corrections by kind and by language, and checks for the next pair build.

  python -X utf8 train/pair_report.py                              # data/train/pairs.jsonl
  python -X utf8 train/pair_report.py data/train/pairs_v2.jsonl --show 5
  python -X utf8 train/pair_report.py new_pairs.jsonl --write new_pairs_checked.jsonl

CPU only; the input file is never changed. For every pair the detector (eval/detect.py of langleak-bench) is run
on the answer with the slip and on the corrected answer, and what disappeared is counted:

  CJK character        a Chinese, Japanese or Korean character in a language that does not use it
  other script         a letter of another foreign script
  glued word           a word made of two scripts written together
  Latin word           a Latin-script word inside text in another script (the rule that counts for the language)
  English word         an English word inside text in a Latin-script language
  name rewritten       a product name, a CamelCase word or an abbreviation that the correction dropped or rewrote
                       (pairs_lib.lost_names); this is not a slip, and a pair that does it teaches the wrong thing

One pair can hold several kinds, so the kinds do not add up to the number of pairs. "Corrections" counts the single
fragments that disappeared.

A correction also changes words that the detector did not report. These changes are sorted into classes
(pairs_lib.edit_class). Most of them are real slips that the detector misses (an English word in a text in Latin
script, a misspelt or glued native word), so their number is not a number of bad pairs.

Checks for the next pair build (the limits are options; the defaults were set on data/train/pairs.jsonl):

  name            reject: pairs_lib.lost_names() reports something
  dropped         reject: one stretch of the corrected answer is more than --max-drop characters shorter than
                  it was (a sentence deleted, or a run of foreign words deleted and not translated)
  gloss           reject: a Latin word in brackets after the native term was deleted
  capitalised     read by hand: a capitalised Latin word that the detector did not report was replaced by text in
                  the script of the answer; it may be a name
"""
import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import detect  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairs_lib  # noqa: E402

KINDS = ["CJK character", "other script", "glued word", "Latin word", "English word", "name rewritten"]


def corrections(row):
    """{kind: [fragments that the correction removed]} and the fragments the detector saw in the original."""
    lang = row["lang"]
    L = detect.LANGS[lang]
    a = detect.analyse(lang, row["rejected"], row["prompt"])
    b = detect.analyse(lang, row["chosen"], row["prompt"])
    latin = "latin_mid" if L["spaces"] else "latin_lower"
    out = {
        "CJK character": pairs_lib.removed(a["cjk"], b["cjk"]),
        "other script": pairs_lib.removed(a["other"], b["other"]),
        "glued word": pairs_lib.removed(a["glued"], b["glued"]),
        "Latin word": [] if "latin" in L["native"] else pairs_lib.removed(a[latin], b[latin]),
        "English word": pairs_lib.removed(a["english"], b["english"]) if "latin" in L["native"] else [],
        "name rewritten": pairs_lib.lost_names(row["rejected"], row["chosen"]),
    }
    flagged = []
    for key in ("cjk", "other", "glued", "latin_mid", "latin_lower", "english"):
        flagged += [f for f in a[key] if f not in flagged]
    return out, flagged


def quantiles(values, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)):
    v = sorted(values)
    return [v[min(len(v) - 1, int(q * len(v)))] for q in qs]


def report(path, a):
    with open(path, encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    langs = sorted({r["lang"] for r in rows}, key=lambda k: list(detect.LANGS).index(k))
    by_kind = collections.Counter()
    items = collections.Counter()
    by_lang = collections.defaultdict(collections.Counter)
    n_lang = collections.Counter(r["lang"] for r in rows)
    no_kind, failed = [], collections.defaultdict(list)
    outside_n, ratios = [], []
    classes = {False: collections.Counter(), True: collections.Counter()}
    for r in rows:
        kinds, flagged = corrections(r)
        for k, v in kinds.items():
            if v:
                by_kind[k] += 1
                items[k] += len(v)
                by_lang[r["lang"]][k] += 1
        if not any(kinds[k] for k in KINDS[:-1]):
            no_kind.append(r)
        out = pairs_lib.outside_edits(r["rejected"], r["chosen"], flagged, a.slack)
        ratio = pairs_lib.length_ratio(r["rejected"], r["chosen"])
        outside_n.append(len(out))
        ratios.append(ratio)
        if kinds["name rewritten"]:
            failed["name"].append((r, ", ".join(kinds["name rewritten"])))
        lost, before, after = pairs_lib.largest_drop(r["rejected"], r["chosen"])
        if lost > a.max_drop:
            failed["dropped"].append((r, f"{lost} characters: {before.strip()[:120]!r} -> {after.strip()[:60]!r}"))
        latin_native = "latin" in detect.LANGS[r["lang"]]["native"]
        found = collections.defaultdict(list)
        for x, y in out:
            c = pairs_lib.edit_class(x, y, latin_native)
            classes[latin_native][c] += 1
            found[c].append(f"{x.strip()!r} -> {y.strip()!r}")
        if found["Latin gloss removed"]:
            failed["gloss"].append((r, "; ".join(found["Latin gloss removed"])))
        if found["capitalised Latin word replaced"]:
            failed["capitalised"].append((r, "; ".join(found["capitalised Latin word replaced"])))
    print(f"## {os.path.relpath(path, ROOT).replace(os.sep, '/')}: {len(rows)} pairs\n")
    print("| kind of correction | pairs | corrections |")
    print("|---|---:|---:|")
    for k in KINDS:
        print(f"| {k} | {by_kind[k]} | {items[k]} |")
    print(f"\nPairs in which the detector sees no fragment disappear: {len(no_kind)}.\n")
    print("| language | pairs | " + " | ".join(KINDS) + " |")
    print("|---|---:|" + "---:|" * len(KINDS))
    for lang in langs:
        print(f"| {lang} | {n_lang[lang]} | " + " | ".join(str(by_lang[lang][k]) for k in KINDS) + " |")
    print(f"\nChanges that are not at a slip, per pair (slack {a.slack} words): "
          + ", ".join(f"{k}: {v}" for k, v in sorted(collections.Counter(min(n, 6) for n in outside_n).items())).replace("6:", "6 or more:"))
    print("Characters of the corrected answer / characters of the original, quantiles 0, 5, 25, 50, 75, 95, 100%: "
          + ", ".join(f"{q:.3f}" for q in quantiles(ratios)))
    print("\n| change not at a reported slip | languages in Latin script | other languages |")
    print("|---|---:|---:|")
    for c in pairs_lib.EDIT_CLASSES:
        print(f"| {c} | {classes[True][c]} | {classes[False][c]} |")
    print("\n| check | pairs |")
    print("|---|---:|")
    print(f"| reject, name: a name or abbreviation rewritten | {len(failed['name'])} |")
    print(f"| reject, dropped: one stretch lost more than {a.max_drop} characters | {len(failed['dropped'])} |")
    print(f"| reject, gloss: a Latin word in brackets deleted | {len(failed['gloss'])} |")
    any_fail = {(r["lang"], r["n"], r.get("seed", 0)) for k in ("name", "dropped", "gloss") for r, _ in failed[k]}
    print(f"| any of the three | {len(any_fail)} |")
    print(f"| read by hand, capitalised: a capitalised Latin word replaced | {len(failed['capitalised'])} |")
    for name, v in failed.items():
        for r, why in v[:None if name in a.all else a.show]:
            print(f"\n[{name}] {r['lang']} n={r['n']} seed={r.get('seed', 0)}: {why}")
    for r in no_kind[:a.show]:
        print(f"\n[no fragment disappears] {r['lang']} n={r['n']} seed={r.get('seed', 0)}: fragments {r.get('fragments')}")
    print()
    return [r for r in rows if (r["lang"], r["n"], r.get("seed", 0)) not in any_fail]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=[os.path.join(ROOT, "data", "train", "pairs.jsonl")])
    ap.add_argument("--slack", type=int, default=2, help="words next to a slip that may change with it")
    ap.add_argument("--max-drop", type=int, default=30)
    ap.add_argument("--all", nargs="*", default=[], metavar="CHECK",
                    help="print every pair of these checks (name, dropped, gloss, capitalised)")
    ap.add_argument("--show", type=int, default=0, help="print this many pairs per failed check")
    ap.add_argument("--write", metavar="FILE",
                    help="write the pairs that pass the three reject checks to this file (one input file only)")
    a = ap.parse_args()
    if a.write and len(a.files) != 1:
        sys.exit("--write takes one input file")
    if a.write and os.path.abspath(a.write) == os.path.abspath(a.files[0]):
        sys.exit("--write must name another file than the input")
    for path in a.files:
        kept = report(path, a)
        if a.write:
            with open(a.write, "w", encoding="utf8", newline="") as f:
                for r in kept:
                    f.write(json.dumps(r, ensure_ascii=False) + chr(10))
            print(f"{len(kept)} pairs written to {a.write}")


if __name__ == "__main__":
    main()
