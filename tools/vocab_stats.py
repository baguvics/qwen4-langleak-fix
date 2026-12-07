"""Vocabulary and output-head statistics, read straight from the GGUF (CPU only, the model is never run).

  python -X utf8 tools/vocab_stats.py            # token counts per script class
  python -X utf8 tools/vocab_stats.py --norms    # also mean output.weight row norm per script (dequantises ~2 GB)

Writes data/vocab_classes.json (counts) and, with --norms, data/head_norms.json.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402


def token_class(info, ttype):
    if ttype in (3, 4):
        return "special"
    if not info["complete"]:
        return "partial_utf8"
    sc = info["scripts"]
    if not sc:
        return "neutral"
    if len(sc) > 1:
        return "mixed:" + "+".join(sorted(sc)) if len(sc) == 2 else "mixed:3+"
    s = next(iter(sc))
    if s == "latin":
        t = info["text"]
        if not t.isascii():
            return "latin_accented"
        if info["ascii_lower_word"]:
            return "latin_lower_word_space" if info["lead_space"] else "latin_lower_word_glue"
        return "latin_other_space" if info["lead_space"] else "latin_other_glue"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--norms", action="store_true")
    a = ap.parse_args()
    cfg = lfcore.load_local(a.local)
    r = lfcore.gguf_reader(cfg)
    toks, types = lfcore.read_vocab(r)
    infos = [lfcore.token_info(t) for t in toks]
    cls = [token_class(i, ty) for i, ty in zip(infos, types)]
    cnt = collections.Counter(cls)
    print(f"vocabulary: {len(toks)} tokens")
    for k, v in cnt.most_common():
        print(f"  {k:28s} {v:7d}")
    lead = collections.Counter()
    for t, i in zip(toks, infos):
        if not i["complete"]:
            lead[",".join(sorted(lfcore.utf8_lead_script(t))) or "continuation only"] += 1
    print("partial UTF-8 pieces by what their lead byte can start:")
    for k, v in lead.most_common():
        print(f"  {v:6d}  {k}")
    os.makedirs(os.path.join(lfcore.ROOT, "data"), exist_ok=True)
    with open(os.path.join(lfcore.ROOT, "data", "vocab_classes.json"), "w", encoding="utf8") as f:
        json.dump({"n_vocab": len(toks), "classes": dict(cnt), "partial_leads": dict(lead)}, f, indent=1)
    if not a.norms:
        return
    import numpy as np
    import gguf
    t = next(x for x in r.tensors if x.name == "output.weight")
    print(f"output.weight: shape {t.shape.tolist()} type {t.tensor_type.name} {t.n_bytes / 2**20:.1f} MiB")
    W = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)   # [n_vocab, n_embd]
    assert W.shape[0] == len(toks), W.shape
    norms = np.linalg.norm(W, axis=1)
    by = collections.defaultdict(list)
    for n, c in zip(norms, cls):
        by[c.split(":")[0] if c.startswith("mixed") else c].append(float(n))
    ref = float(np.mean(by["han"]))
    out = {}
    print(f"{'class':28s} {'tokens':>7s} {'mean norm':>9s} {'vs Han':>7s}")
    for k, v in sorted(by.items(), key=lambda kv: -np.mean(kv[1])):
        m = float(np.mean(v))
        out[k] = {"tokens": len(v), "mean_norm": round(m, 4), "rel_han": round(m / ref, 3)}
        print(f"{k:28s} {len(v):7d} {m:9.4f} {m / ref:7.1%}")
    with open(os.path.join(lfcore.ROOT, "data", "head_norms.json"), "w", encoding="utf8") as f:
        json.dump({"tensor_type": t.tensor_type.name, "classes": out}, f, indent=1)


if __name__ == "__main__":
    main()
