"""Remove instructions from a prompts file before any answer is generated (topic overlap rule).

  python -X utf8 train/drop_prompts.py data/train3/prompts.jsonl 1002
The full file is kept next to it as prompts_all.jsonl; the list of removed numbers goes to dropped.json.
"""
import json
import os
import shutil
import sys

path, drop = sys.argv[1], {int(x) for x in sys.argv[2:]}
d = os.path.dirname(path)
full = os.path.join(d, "prompts_all.jsonl")
if not os.path.exists(full):
    shutil.copyfile(path, full)
rows = [json.loads(line) for line in open(full, encoding="utf8") if line.strip()]
keep = [r for r in rows if r["n"] not in drop]
with open(path, "w", encoding="utf8", newline="\n") as f:
    for r in keep:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(os.path.join(d, "dropped.json"), "w", encoding="utf8") as f:
    json.dump(sorted(drop), f)
print(f"prompts: {len(rows)} -> {len(keep)} ({len(drop)} instructions removed: {sorted(drop)}); usable: {sum(r['ok'] for r in keep)}")
