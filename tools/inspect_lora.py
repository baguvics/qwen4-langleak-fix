"""Describe an output.weight LoRA (GGUF): which token classes each rank-1 column lowers, and by how much.

  python -X utf8 tools/inspect_lora.py <adapter.gguf>

CPU only. For every column of lora_b it prints the median delta per token class (in logits per unit of detector
activation). Useful to compare adapters: for example whether a column treats glued Latin word pieces differently
from space-prefixed Latin words.
"""
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402
from vocab_stats import token_class  # noqa: E402

SHOW = ["han", "kana", "hangul", "cyrillic", "greek", "arabic", "hebrew", "devanagari", "thai", "latin_accented",
        "latin_lower_word_space", "latin_lower_word_glue", "latin_other_space", "latin_other_glue", "neutral"]


def main():
    cfg = lfcore.load_local()
    path = sys.argv[1] if len(sys.argv) > 1 else cfg["lora_lpfchan"]
    r = lfcore.gguf_reader(cfg, path)
    t = {x.name: x for x in r.tensors}
    A = np.array(t["output.weight.lora_a"].data, dtype=np.float32).reshape(t["output.weight.lora_a"].shape[::-1].tolist())
    B = np.array(t["output.weight.lora_b"].data, dtype=np.float32).reshape(t["output.weight.lora_b"].shape[::-1].tolist())
    alpha = float(r.fields["adapter.lora.alpha"].parts[-1][0])
    rank = A.shape[0]
    print(f"rank {rank}, alpha {alpha}, scale {alpha / rank:g}; lora_a {A.shape}, lora_b {B.shape}")
    print(f"detector row norms: min {np.linalg.norm(A, axis=1).min():.3f} median {np.median(np.linalg.norm(A, axis=1)):.3f} max {np.linalg.norm(A, axis=1).max():.3f}")
    raws, types = lfcore.read_vocab(lfcore.gguf_reader(cfg))
    cls = np.array([token_class(lfcore.token_info(x), ty).split(":")[0] for x, ty in zip(raws, types)])
    idx = {c: np.where(cls == c)[0] for c in SHOW}
    print("median delta per token class, one line per column (0 = untouched):")
    print("col  " + " ".join(f"{c[:9]:>9s}" for c in SHOW))
    for k in range(rank):
        col = B[:, k] * (alpha / rank)
        print(f"{k:3d}  " + " ".join(f"{np.median(col[idx[c]]):9.2f}" if len(idx[c]) else "        -" for c in SHOW))
    tiers = collections.Counter(np.round(B.ravel(), 2).tolist())
    print("most common values in lora_b:", ", ".join(f"{v:g} x{n}" for v, n in tiers.most_common(12)))


if __name__ == "__main__":
    main()
