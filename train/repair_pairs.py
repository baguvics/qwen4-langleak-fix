"""Repair an existing pairs file instead of generating it again.

  python -X utf8 train/repair_pairs.py                      # data/train/pairs.jsonl -> data/train/pairs_v2.jsonl
  python -X utf8 train/repair_pairs.py --show               # also print every change

CPU only. Applies train/pair_fixes.json, a hand-reviewed list:
  - pairs of instructions whose topic is also in an evaluation set are dropped;
  - a request that itself carried a foreign word is fixed;
  - where a correction rewrote or dropped a name, an abbreviation or a term, that stretch of the corrected answer is
    set back to the original wording, so the pair no longer teaches the rewrite. The other corrections of the pair
    stay. A pair with no difference left is dropped;
  - a single Greek letter that a correction removed from a formula is put back.
Then it prints what pairs_lib.lost_names() still reports, for reading by hand.
"""
import argparse
import collections
import difflib
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs_lib import lost_names  # noqa: E402

TOK = re.compile(r"\s+|[A-Za-z][A-Za-z0-9]*|[^\W\d_A-Za-z]+|\d+|.", re.S)
GREEK = re.compile(r"[Ͱ-Ͽ]")


def restore(rejected, chosen, wanted):
    """Set every differing stretch for which wanted(original tokens, corrected tokens) is true back to the original.
    Returns (new corrected text, list of (original stretch, corrected stretch))."""
    a, b = TOK.findall(rejected), TOK.findall(chosen)
    out, done = [], []
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal" and wanted(a[a0:a1], b[b0:b1]):
            out += a[a0:a1]
            done.append(("".join(a[a0:a1]), "".join(b[b0:b1])))
        else:
            out += b[b0:b1]
    return "".join(out), done


def lone_greek(tokens):
    return [t for t in tokens if len(t) == 1 and GREEK.match(t)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=os.path.join(ROOT, "data", "train", "pairs.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "train", "pairs_v2.jsonl"))
    ap.add_argument("--fixes", default=os.path.join(ROOT, "train", "pair_fixes.json"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    with open(a.fixes, encoding="utf8") as f:
        fx = json.load(f)
    with open(a.pairs, encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    drop_n = {int(k) for k in fx["drop_instructions"]}
    count = collections.Counter()
    used = set()
    out = []
    for r in rows:
        key = (r["lang"], r["n"], r.get("seed", 0))
        if r["n"] in drop_n:
            count["dropped: topic also in an evaluation set"] += 1
            continue
        r = dict(r)
        for p in fx["fix_prompts"]:
            if (r["lang"], r["n"]) == (p["lang"], p["n"]) and p["old"] in r["prompt"]:
                r["prompt"] = r["prompt"].replace(p["old"], p["new"])
                count["request fixed"] += 1
                used.add(("prompt", p["lang"], p["n"]))
        changed = []
        for i, e in enumerate(fx["restore"]):
            if key == (e["lang"], e["n"], e["seed"]):
                tok = e["token"]
                r["chosen"], done = restore(r["rejected"], r["chosen"], lambda x, y, tok=tok: tok in x and tok not in y)
                changed += done
                if done:
                    used.add(("restore", i))
        for i, e in enumerate(fx["replace_in_chosen"]):
            if key == (e["lang"], e["n"], e["seed"]) and e["old"] in r["chosen"]:
                r["chosen"] = r["chosen"].replace(e["old"], e["new"])
                changed.append((e["new"], e["old"]))
                used.add(("replace", i))
        if r["lang"] != "el":
            r["chosen"], done = restore(r["rejected"], r["chosen"],
                                        lambda x, y: bool(lone_greek(x)) and len(lone_greek(y)) < len(lone_greek(x)))
            changed += done
        if changed:
            count["pairs with a stretch set back to the original"] += 1
            count["stretches set back"] += len(changed)
            if a.show:
                for orig, corr in changed:
                    print(f"  {key}: {corr!r} -> {orig!r}")
        if r["chosen"] == r["rejected"]:
            count["dropped: no difference left"] += 1
            continue
        if changed:
            r["repaired"] = True
        out.append(r)
    missing = [("prompt", p["lang"], p["n"]) for p in fx["fix_prompts"] if ("prompt", p["lang"], p["n"]) not in used]
    missing += [("restore", e) for i, e in enumerate(fx["restore"]) if ("restore", i) not in used and e["n"] not in drop_n]
    missing += [("replace", e) for i, e in enumerate(fx["replace_in_chosen"]) if ("replace", i) not in used and e["n"] not in drop_n]
    with open(a.out, "w", encoding="utf8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(a.out, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    print(f"{len(rows)} pairs in, {len(out)} out -> {a.out}\nsha256 {digest}")
    for k, v in count.items():
        print(f"  {k}: {v}")
    by = collections.Counter(r["lang"] for r in out)
    print("  per language: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])))
    if missing:
        print("ENTRIES OF THE FIX LIST THAT MATCHED NOTHING:")
        for m in missing:
            print("  ", m)
    left = [(r["lang"], r["n"], r.get("seed", 0), lost_names(r["rejected"], r["chosen"])) for r in out]
    left = [x for x in left if x[3]]
    print(f"pairs where lost_names() still reports something (read by hand, see pair_fixes.json): {len(left)}")
    if a.show:
        for x in left:
            print("  ", x)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
