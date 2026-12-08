"""How close is every training request to every evaluation prompt? (needs a GPU or patience; no training involved)

  python topic_overlap.py --pairs pairs.jsonl --instructions instructions.json \
      --eval prompts.json yisudo.json prompts_sealed.json --out topic_overlap.json

Every training request (the English instruction and its translation in each language of the pairs file) and every
evaluation prompt (all languages, controls included) is embedded with a multilingual sentence-embedding model
(BAAI/bge-m3, dense vector of the first token, normalised). For each training instruction the script reports the
highest cosine similarity between any of its language versions and any evaluation prompt in any language, and the
prompt that gave it. train/repair_pairs.py drops the instructions listed in train/pair_fixes.json; this file is the
measurement that list is checked against.
"""
import argparse
import collections
import json

import torch
from transformers import AutoModel, AutoTokenizer


def embed(texts, tok, model, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to(model.device)
        with torch.no_grad():
            h = model(**enc).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--instructions", required=True)
    ap.add_argument("--eval", nargs="+", required=True, help="prompt files in the format of eval/prompts.json")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with open(a.instructions, encoding="utf8") as f:
        d = json.load(f)
    # a second instructions file numbers its entries from "offset" on, as make_pairs.py does
    instructions = {int(d.get("offset", 0)) + i: text for i, text in enumerate(d["instructions"])}
    train = {(n, "en"): text for n, text in instructions.items()}
    with open(a.pairs, encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            train[(r["n"], r["lang"])] = r["prompt"]
    evals = {}
    for path in a.eval:
        with open(path, encoding="utf8") as f:
            P = json.load(f)
        name = path.replace("\\", "/").split("/")[-1]
        for lang, prompts in P["languages"].items():
            for pid, text in prompts.items():
                evals[(name, lang, pid)] = text
        for c in P.get("controls", []):
            evals[(name, c["lang"], c["id"])] = c["prompt"]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    tk, ek = list(train), list(evals)
    T = embed([train[k] for k in tk], tok, model)
    E = embed([evals[k] for k in ek], tok, model)
    S = T @ E.T
    best = collections.defaultdict(lambda: (-1.0, None, None))
    for i, (n, lang) in enumerate(tk):
        v, j = S[i].max(0)
        if v.item() > best[n][0]:
            best[n] = (round(v.item(), 4), lang, ek[j.item()])
    rows = [dict(n=n, instruction=instructions[n], similarity=best[n][0], train_lang=best[n][1],
                 eval_file=best[n][2][0], eval_lang=best[n][2][1], eval_id=best[n][2][2], eval_prompt=evals[best[n][2]])
            for n in sorted(best, key=lambda n: -best[n][0])]
    # the same from the other side: for every evaluation topic, the closest training instruction
    by_eval = collections.defaultdict(lambda: (-1.0, None))
    for j, (name, lang, pid) in enumerate(ek):
        v, i = S[:, j].max(0)
        key = (name, pid if not pid.startswith("c") else pid.rsplit("_", 1)[0])
        if v.item() > by_eval[key][0]:
            by_eval[key] = (round(v.item(), 4), tk[i.item()][0])
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(dict(model=a.model, train_texts=len(tk), eval_texts=len(ek), by_instruction=rows,
                       by_eval_topic=[dict(file=k[0], id=k[1], similarity=v[0], n=v[1], instruction=instructions[v[1]])
                                      for k, v in sorted(by_eval.items(), key=lambda kv: -kv[1][0])]),
                  f, ensure_ascii=False, indent=1)
    for r in rows:
        print(f"{r['similarity']:.3f}  n={r['n']:4d} [{r['train_lang']}]  {r['instruction'][:70]:70s}  ~ {r['eval_file']} {r['eval_lang']} {r['eval_id']}")


if __name__ == "__main__":
    main()
