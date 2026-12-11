"""Fetch a small fitting / held-out corpus for the head LoRA: the opening paragraphs of Wikipedia articles.

  python -X utf8 tools/build_corpus.py                # ~150 passages per language edition -> data/corpus.jsonl
  python -X utf8 tools/build_corpus.py --per-lang 300
  python -X utf8 tools/build_corpus.py --langs de,fr    # add editions that failed (rate limit) to the existing file

Source: the `wikimedia/wikipedia` dataset on Hugging Face (snapshot 20231101), read through the public
datasets-server rows API, so nothing but the standard library is needed and only a few MB are downloaded.
Text licence: CC BY-SA 4.0 and GFDL (Wikipedia). The corpus is used only to read the model's hidden states while it
processes ordinary text in each language; no Wikipedia text is redistributed with this repository.

Each line: {"group", "lang", "split": "fit" | "held", "text"}. Every fifth passage is held out.
The zh edition mixes Simplified and Traditional pages: groups.json filters them ("simplified" keeps passages with
five or more Simplified-only characters, "traditional" keeps passages with none; the characters are those of the
table han_forms.txt next to lfcore.py, no package is needed).
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
CODE = [
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fibonacci(i) for i in range(10)])",
    "import json\n\nwith open('config.json') as f:\n    config = json.load(f)\nfor key, value in config.items():\n    print(f'{key}: {value}')",
    "#include <stdio.h>\n\nint main(void) {\n    for (int i = 0; i < 10; i++) {\n        printf(\"%d\\n\", i * i);\n    }\n    return 0;\n}",
    "const items = [3, 1, 2];\nconst sorted = [...items].sort((a, b) => a - b);\nconsole.log(sorted.map((x) => x * 2).join(', '));",
    "SELECT name, COUNT(*) AS orders FROM customers JOIN orders ON customers.id = orders.customer_id GROUP BY name ORDER BY orders DESC LIMIT 10;",
    "fn main() {\n    let v: Vec<u32> = (1..=5).collect();\n    let sum: u32 = v.iter().sum();\n    println!(\"sum = {}\", sum);\n}",
    "curl -s https://example.com/api/items | jq '.[] | select(.price > 10) | .name'",
    "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, x):\n        self.items.append(x)\n    def pop(self):\n        return self.items.pop()",
]


def rows(lang, offset, length):
    q = urllib.parse.urlencode(dict(dataset="wikimedia/wikipedia", config=f"20231101.{lang}", split="train", offset=offset, length=length))
    req = urllib.request.Request(API + "?" + q, headers={"User-Agent": "langleak-corpus/0.1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return [x["row"] for x in json.loads(r.read().decode("utf8"))["rows"]]
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                print(f"   {lang}: {e}")
                return []
            time.sleep(3 * (attempt + 1))


def passages(text, max_chars):
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if len(para) < 200 or para.count("|") > 3:
            continue
        out.append(re.sub(r"\s+", " ", para)[:max_chars])
        if len(out) == 2:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=150)
    ap.add_argument("--max-chars", type=int, default=500)
    ap.add_argument("--langs", default="", help="only these Wikipedia editions (comma list); appends to the file")
    ap.add_argument("--out", default=os.path.join(lfcore.ROOT, "data", "corpus.jsonl"))
    a = ap.parse_args()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "groups.json"), encoding="utf8") as f:
        G = json.load(f)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n_all = 0
    only = [x for x in a.langs.split(",") if x]
    with open(a.out, "a" if only else "w", encoding="utf8") as out:
        for group, spec in list(G["groups"].items()) + list(G["controls"].items()):
            if spec.get("builtin") == "code":
                if only:
                    continue
                for i, c in enumerate(CODE):
                    out.write(json.dumps(dict(group=group, lang="code", split="held" if i % 5 == 4 else "fit", text=c), ensure_ascii=False) + "\n")
                continue
            for lang in spec["wiki"]:
                if only and lang not in only:
                    continue
                time.sleep(2)   # stay under the API rate limit
                got, offset = [], 0
                while len(got) < a.per_lang and offset < a.per_lang * 4:
                    batch = rows(lang, offset, 100)
                    if not batch:
                        break
                    offset += 100
                    for row in batch:
                        for p in passages(row.get("text") or "", a.max_chars):
                            if spec.get("filter"):
                                simp = sum(lfcore.han_is_leak(c, "big5") for c in p if lfcore.script_of(c) == "han")
                                if (spec["filter"] == "simplified") != (simp >= 5) or (spec["filter"] == "traditional" and simp):
                                    continue
                            got.append(p)
                for i, p in enumerate(got[:a.per_lang]):
                    out.write(json.dumps(dict(group=group, lang=lang, split="held" if i % 5 == 4 else "fit", text=p), ensure_ascii=False) + "\n")
                n_all += len(got[:a.per_lang])
                print(f"{group:10s} {lang:7s} {len(got[:a.per_lang])} passages")
    print(f"wrote {a.out} ({n_all} passages)")


if __name__ == "__main__":
    main()
