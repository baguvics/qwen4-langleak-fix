"""Capture final hidden states (the input of output.weight) with a stock llama-server. NEEDS THE GPU.

  # start the server yourself, embeddings mode, per-token output:
  #   llama-server -m <model> --embeddings --pooling none -c 4096 -b 512 -ub 512 -ngl 99 --port 8194 [your usual flags]
  python -X utf8 tools/capture_hidden.py --url http://127.0.0.1:8194

Input:  data/corpus.jsonl (tools/build_corpus.py)
Output: data/hidden/<group>.<split>.npz with H [n, n_embd] float16 and Y [n] int32 (the token that followed).

How: every passage is placed as the assistant's answer to a short request in the chat template, the whole string is
sent to /embeddings, and with `--pooling none` the server returns one vector per token: the `result_norm` tensor, which
is exactly what output.weight is multiplied with. Only positions inside the passage are kept, and each state is paired
with the token that came next, so the states are "the model is about to continue this language".
The number of vectors is checked against /tokenize for every passage, so vectors and tokens line up.
"""
import argparse
import collections
import json
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402

ASK = "Write a short text."


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8194")
    ap.add_argument("--corpus", default=os.path.join(lfcore.ROOT, "data", "corpus.jsonl"))
    ap.add_argument("--out", default=os.path.join(lfcore.ROOT, "data", "hidden"))
    ap.add_argument("--stride", type=int, default=2, help="keep every Nth position (neighbouring states are similar)")
    ap.add_argument("--limit", type=int, default=0, help="passages per group and split (0 = all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tpl = post(a.url + "/apply-template", {"messages": [{"role": "user", "content": ASK}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    n_prefix = len(post(a.url + "/tokenize", {"content": tpl, "add_special": True, "parse_special": True})["tokens"])
    print(f"chat prefix: {n_prefix} tokens")
    rows = [json.loads(line) for line in open(a.corpus, encoding="utf8")]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["group"], r["split"])].append(r["text"])
    for (group, split), texts in by.items():
        if a.limit:
            texts = texts[:a.limit]
        H, Y = [], []
        for i, text in enumerate(texts):
            full = tpl + text
            toks = post(a.url + "/tokenize", {"content": full, "add_special": True, "parse_special": True})["tokens"]
            emb = post(a.url + "/embeddings", {"content": full})
            vec = emb[0]["embedding"] if isinstance(emb, list) else emb["embedding"]
            if len(vec) != len(toks):
                sys.exit(f"{group}: {len(vec)} vectors for {len(toks)} tokens - is the server running with --embeddings --pooling none?")
            v = np.asarray(vec, dtype=np.float32)
            # state at position p predicts token p+1; keep positions from the last prefix token to the one before the end
            pos = np.arange(n_prefix - 1, len(toks) - 1, a.stride)
            H.append(v[pos].astype(np.float16))
            Y.append(np.asarray(toks, dtype=np.int32)[pos + 1])
            print(f"  {group}.{split} {i + 1}/{len(texts)}", end="\r")
        if H:
            H = np.concatenate(H)
            Y = np.concatenate(Y)
            np.savez(os.path.join(a.out, f"{group}.{split}.npz"), H=H, Y=Y)
            print(f"{group}.{split}: {H.shape[0]} states, mean norm {np.linalg.norm(H.astype(np.float32), axis=1).mean():.2f}      ")


if __name__ == "__main__":
    main()
