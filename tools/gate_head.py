"""Offline check of a head LoRA before any GPU run: how much each class of tokens moves in each language.

  python -X utf8 tools/gate_head.py --head data/head.gguf --groups tools/groups_latinhan.json \
      --states data/hidden_gen --vocab data/vocab.bin

Inputs:
  --head    the head file (A is read from it).
  --groups  the profile (B is rebuilt from it with fit_head_lora.mask_column, so a profile can be tried before fitting).
  --states  a folder with <lang>.gen.npz (H [n, n_embd], Y [n]): hidden states of answers in that language, captured
            with tools/capture_hidden.py; Y is the token that was written next. Optional ctrl_en.held.npz and
            ctrl_code.held.npz for English and code.
  --vocab   data/vocab.bin from tools/dump_vocab.py.

For every language it prints, for the classes that language is written with, the median shift over all states and
the median over the states where a token of that class is written next ("next"), and for Han and the own script the
share of written positions moved by more than 1 logit. A mean near 0 can hide a tail: in our runs the Japanese kanji
mean was 0.0 while 14% of the written kanji positions were lowered by more than 1, and one of those positions started
a runaway answer. Limits (as used in this repository): own script within 0.3, written positions below -1 at most 5%,
a capitalised common English word at least 1 logit below the own script, English and code within 0.3.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import benchlink  # noqa: E402,F401
import lfcore  # noqa: E402
import fit_head_lora as F  # noqa: E402

NATIVE = {"ru": "cyrillic", "uk": "cyrillic", "el": "greek", "th": "thai", "he": "hebrew", "ar": "arabic",
          "hi": "devanagari", "ko": "hangul", "ja": "kana", "zh": "han", "zh_Hant": "han",
          "de": "latin", "fr": "latin", "es": "latin", "hu": "latin"}
LATIN = ("de", "fr", "es", "hu")


def read_vocab(path):
    raw = open(path, "rb").read()
    n = struct.unpack_from("<I", raw, 0)[0]
    o, raws, types = 4, [], []
    for _ in range(n):
        ty, ln = struct.unpack_from("<BH", raw, o)
        o += 3
        raws.append(raw[o:o + ln])
        types.append(ty)
        o += ln
    return raws, types


def read_a(path):
    """A [columns, n_embd] of a head file. Needs the gguf package (pip install gguf, or GGUF_PY=<llama.cpp>/gguf-py)."""
    if os.environ.get("GGUF_PY"):
        sys.path.insert(0, os.environ["GGUF_PY"])
    import gguf
    t = {x.name: x for x in gguf.GGUFReader(path).tensors}
    a = np.array(t["output.weight.lora_a"].data, dtype=np.float32)
    return a.T if a.shape[0] > a.shape[1] else a


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--head", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--max-states", type=int, default=20000)
    a = ap.parse_args()
    G = json.load(open(a.groups, encoding="utf8"))
    groups = list(G["groups"])
    raws, types = read_vocab(a.vocab)
    infos = [lfcore.token_info(x) for x in raws]
    B = np.stack([F.mask_column(G["groups"][g], G["tiers"], infos, raws, types) for g in groups], axis=1)
    A = read_a(a.head)
    assert A.shape[0] == B.shape[1], f"head has {A.shape[0]} columns, profile {B.shape[1]}"
    common = F.common_english(G["tiers"])
    n = len(infos)
    ok = np.array([types[i] not in (3, 4) and infos[i]["complete"] and bool(infos[i]["scripts"]) for i in range(n)])

    def body(i):
        return infos[i]["text"].strip()

    def mask(pred):
        return np.array([bool(ok[i]) and pred(i) for i in range(n)])

    def capword(i):
        b = body(i)
        return infos[i]["lead_space"] and b.isascii() and b.isalpha() and len(b) >= 4 and not b.islower()
    C = {"low_sp": mask(lambda i: infos[i]["lead_space"] and infos[i]["ascii_lower_word"]),
         "glue_low": mask(lambda i: infos[i]["glue_latin"] and infos[i]["ascii_lower_word"]),
         "accented": mask(lambda i: infos[i]["scripts"] == {"latin"} and not body(i).isascii()),
         "cap_common": mask(lambda i: capword(i) and body(i).lower() in common),
         "cap_name": mask(lambda i: capword(i) and body(i).lower() not in common),
         "han": mask(lambda i: infos[i]["scripts"] == {"han"})}
    for s in set(NATIVE.values()) - {"latin", "han"}:
        C["own_" + s] = mask(lambda i, s=s: infos[i]["scripts"] == {s})
    mean_b = {k: B[m].mean(0) for k, m in C.items()}
    rows = [(L, os.path.join(a.states, L + ".gen.npz")) for L in NATIVE]
    rows += [(L, os.path.join(a.states, f"ctrl_{L}.held.npz")) for L in ("en", "code")]
    fails = []
    for L, p in rows:
        if not os.path.exists(p):
            continue
        z = np.load(p)
        H = z["H"][:a.max_states].astype(np.float32)
        Y = z["Y"][:a.max_states] if "Y" in z.files else None
        act = H @ A.T
        if L in LATIN + ("en", "code"):
            own = ["low_sp", "glue_low", "accented", "cap_name"]
        elif L == "ja":
            own = ["own_kana", "han"]
        elif L.startswith("zh"):
            own = ["han"]
        else:
            own = ["own_" + NATIVE[L]]
        parts = []
        for k in own:
            allst = float(np.median(act @ mean_b[k]))
            text = f"{k} {allst:+.2f}"
            if Y is not None and C[k][Y].sum() >= 20:
                sel = C[k][Y]
                per = np.einsum("nk,nk->n", act[sel], B[Y[sel]])
                low = float((per < -1).mean())
                text += f" / next {float(np.median(per)):+.2f}, below -1 {low:.0%}"
                if low > 0.05 and k in ("han",) + tuple("own_" + s for s in NATIVE.values()):
                    fails.append(f"{L} {k}: {low:.0%} of written positions below -1")
                if abs(float(np.median(per))) > 0.3:
                    fails.append(f"{L} {k}: next {float(np.median(per)):+.2f}")
            if L in ("en", "code") and abs(allst) > 0.3:
                fails.append(f"{L} {k}: {allst:+.2f}")
            parts.append(text)
        if L not in LATIN + ("en", "code") and not L.startswith("zh") and C["cap_common"].any():
            gap = float(np.median(act @ mean_b["cap_common"]) - np.median(act @ mean_b[own[0]]))
            parts.append(f"cap_common - own {gap:+.2f}")
            if gap > -1:
                fails.append(f"{L}: capitalised common word only {gap:+.2f} below the own script")
        print(f"{L:8s} " + " | ".join(parts))
    print("GATE", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  ", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
