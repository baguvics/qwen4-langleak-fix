"""Fit a rank-K LoRA on output.weight in closed form and write it as a llama.cpp `--lora` GGUF. CPU only.

  python -X utf8 tools/fit_head_lora.py                    # data/hidden/*.npz -> data/head_lora.gguf
  python -X utf8 tools/fit_head_lora.py --selftest         # synthetic states, checks the maths and the file format

The edit is  delta_W = B @ A  with one column per language group (tools/groups.json):

  A [K, n_embd]  "which group is the model writing now": multi-output ridge regression on captured hidden states.
                 Target 1 for the group's own states, 0 for every other group and for the control states
                 (English, Simplified Chinese, code), so that the edit stays silent there.
  B [n_vocab, K] what to lower while that group is being written: tokens of foreign scripts, and for non-Latin
                 groups Latin tokens in tiers (see "tiers" in groups.json).

This is the same family as LPFchan's Multilingual-Fix LoRA and the Wisp Thai edit (both described in
QwenLM/Qwen4#15). Two things are done differently, each because of a measurement:

  1. Calibrated gain. A ridge detector is shrunk by its penalty, so on real text it reads well below 1 and the
     nominal logit tiers are not reached (a German follow-up in the thread measured about 0.15 of nominal).
     Here every detector row is rescaled so that its median on held-out text of its own group is exactly 1, and the
     95th percentile on every other group and on the controls is printed, so the leak-over is known.
  2. Glue-aware Latin tiers. Latin word pieces without a leading space ("special" in "расположеныspecialные")
     have the largest output-row norms of the whole vocabulary (tools/vocab_stats.py --norms), and they are what
     produces glued words. They get their own, stronger tier; space-prefixed lowercase words get a medium one,
     capitalised words a small one, acronyms and tokens with digits none.

Nothing here needs the GPU, but the hidden states do (tools/capture_hidden.py).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


_COMMON = {}


def common_english(tiers):
    """The `latin_cap_common_top` most frequent English words of the frequency list named by
    `latin_cap_common_list` (one "word count" per line, most frequent first). Empty when the tier is not set."""
    path, top = tiers.get("latin_cap_common_list"), int(tiers.get("latin_cap_common_top", 5000))
    if not path or not tiers.get("latin_cap_common_factor"):
        return frozenset()
    if (path, top) not in _COMMON:
        words = []
        full = os.path.expanduser(path)
        if not os.path.isabs(full):
            full = os.path.join(os.path.dirname(HERE), full)   # relative to the repository root
        if not os.path.exists(full):
            raise SystemExit(f"{full}: missing. Download en_50k.txt of hermitdave/FrequencyWords (content/2018/en, "
                             "CC BY-SA 4.0) to that place; it decides which capitalised pieces count as common words")
        with open(full, encoding="utf-8") as f:
            for line in f:
                w = line.split()[0] if line.strip() else ""
                if w.isascii() and w.isalpha():
                    words.append(w.lower())
                if len(words) >= top:
                    break
        _COMMON[(path, top)] = frozenset(words)
    return _COMMON[(path, top)]


def mask_column(spec, tiers, infos, raws, types):
    native = set(spec["native"])
    foreign_letters = set(spec.get("foreign_letters", ""))   # letters of a sibling language in the same script
    policy = spec.get("latin", "penalise")
    soft = tiers["latin_soft_factor"] if policy == "penalise_soft" else 1.0
    col = np.zeros(len(infos), dtype=np.float32)
    for i, (info, raw, ty) in enumerate(zip(infos, raws, types)):
        if ty in (3, 4):
            continue
        sc = info["scripts"]
        if not sc:
            continue
        if not info["complete"]:
            lead = lfcore.utf8_lead_script(raw)
            if lead and not (lead & (native | {"latin"})):
                col[i] = tiers["foreign_partial_utf8"]
            continue
        text = info["text"]
        han_bad = "han" in sc and ("han" not in native or any(
            lfcore.script_of(c) == "han" and lfcore.han_is_leak(c, spec["han"]) for c in text))
        if han_bad:
            col[i] = spec.get("foreign_han", tiers["foreign_han"])   # a column may carry its own Han tier
        elif "han" in sc and spec.get("han_bonus"):
            # a column that only gives back: the other columns' small readings on Chinese add up to a Han penalty
            col[i] = spec["han_bonus"]
            if "han_bonus_simplified" in spec and any(
                    lfcore.script_of(c) == "han" and lfcore.han_is_leak(c, "big5") for c in text):
                # a Simplified-only form gets less back, or it leaks into Traditional Chinese text
                col[i] = spec["han_bonus_simplified"]
        elif sc - native - {"latin"}:
            col[i] = tiers["foreign_script"]
        elif foreign_letters and any(c in foreign_letters for c in text.lower()):
            col[i] = tiers.get("foreign_letters", tiers["foreign_script"])
        elif "latin" in sc and policy == "free" and spec.get("latin_bonus") and not info["has_digit"]:
            # a Latin-script column gives back what the summed small readings of the other columns take from its own
            # word pieces (sized from the measured sum per class, see groups_latinhan.json)
            body = text.strip()
            letters = "".join(c for c in body if c.isalpha())
            bonus = spec["latin_bonus"]
            if not letters:
                continue
            if not body.isascii():
                col[i] = bonus.get("accented", 0.0)
            elif (not info["glue_latin"] and not letters.islower() and letters == body and len(letters) >= 4
                  and letters.lower() in common_english(tiers)):
                col[i] = bonus.get("cap_common", 0.0)
            elif info["glue_latin"] and letters[0].islower():
                col[i] = bonus.get("glue_lower", 0.0)
            elif not info["glue_latin"] and letters.islower():
                col[i] = bonus.get("space_lower", 0.0)
        elif "latin" in sc and policy != "free" and not info["has_digit"]:
            body = text.strip()
            letters = "".join(c for c in body if c.isalpha())
            if not letters:
                continue
            if not body.isascii():
                col[i] = tiers["latin_accented"] * soft
            elif (tiers.get("camel_min_letters") and not info["glue_latin"] and letters == body
                  and letters[0].islower() and not letters.islower() and len(letters) >= tiers["camel_min_letters"]
                  and body not in tiers.get("camel_exempt", ())):
                # a code identifier after a space (" newInstance", " getElementById"): a word, not a name; the
                # short ones (iPhone, macOS, kWh, pH) stay in the names tier
                col[i] = tiers["latin_space_lower"] * soft
            elif (not info["glue_latin"] and not letters.islower() and letters == body and len(letters) >= 4
                  and letters.lower() in common_english(tiers)):
                # a capitalised or all-caps common English word ("Museum", "Because", "MUSEUM"): a list tells it
                # from a name or brand ("Samsung"), which keeps latin_space_other
                col[i] = tiers["latin_space_lower"] * tiers["latin_cap_common_factor"] * soft
            elif len(letters) > 1 and letters.isupper() and not (info["glue_latin"] and len(letters) >= 5):
                continue                                    # acronyms: API, GPU, USB; a long all-caps piece glued
                                                            # into a word (κοIMPLIEDε) is not one
            elif info["glue_latin"]:
                col[i] = (tiers["latin_glue_lower"] if letters[0].islower() else tiers["latin_glue_other"]) * soft
            else:
                col[i] = (tiers["latin_space_lower"] if letters.islower() else tiers["latin_space_other"]) * soft
    return col


def fit_detectors(X, labels, names, n_groups, lam, ctrl_weight, neg_weight=0.0, irls=0):
    """X [n, d] float32; labels [n] index into names (groups first, then controls). Returns A [n_groups, d]."""
    d = X.shape[1]
    w = np.zeros(len(labels), dtype=np.float64)
    for j in range(len(names)):
        m = labels == j
        if m.any():
            w[m] = (ctrl_weight if j >= n_groups else 1.0) / m.sum()
    w *= len(names) / w.sum()
    Xw = X * w[:, None].astype(np.float32)
    G = (X.T @ Xw).astype(np.float64)
    T = np.zeros((len(labels), n_groups), dtype=np.float32)
    for j in range(n_groups):
        T[labels == j, j] = 1.0
    R = (Xw.T @ T).astype(np.float64)
    reg = lam * np.trace(G) / d
    G[np.diag_indices(d)] += reg
    A = np.linalg.solve(G, R).T.astype(np.float32)
    if not neg_weight or not irls:
        return A
    # A LoRA is linear: a negative reading on another language turns every penalty into a bonus. Asymmetric
    # loss: states of other groups whose reading is below zero get (1 + neg_weight) times their weight, refitted
    # per group (iteratively reweighted least squares) so the negative tail shrinks toward zero.
    for j in range(n_groups):
        off = labels != j
        for _ in range(irls):
            act = X @ A[j]
            wj = w.copy()
            wj[off & (act < 0)] *= 1.0 + neg_weight
            Xj = X * wj[:, None].astype(np.float32)
            Gj = (X.T @ Xj).astype(np.float64)
            Gj[np.diag_indices(d)] += reg
            A[j] = np.linalg.solve(Gj, (Xj.T @ T[:, j]).astype(np.float64)).astype(np.float32)
    return A


def calibrate(A, Xh, lh, names, n_groups):
    act = Xh @ A.T                                     # [n, K]
    report = []
    for j in range(n_groups):
        own = act[lh == j, j]
        if own.size == 0:
            report.append((names[j], None, None, None, None, None))
            continue
        gain = 1.0 / max(1e-6, float(np.median(own)))
        A[j] *= gain
        own = own * gain
        worst_name, worst = "", 0.0
        for k in range(len(names)):
            if k == j or not (lh == k).any():
                continue
            p95 = float(np.percentile(act[lh == k, j] * gain, 95))
            if p95 > worst:
                worst, worst_name = p95, names[k]
        neg = min(float(np.percentile(act[lh == k, j] * gain, 1)) for k in range(len(names)) if k != j and (lh == k).any())
        report.append((names[j], gain, float(np.percentile(own, 10)), worst, worst_name, neg))
    return A, report


def write_lora(path, A, B, description, cfg):
    if cfg.get("gguf_py"):
        sys.path.insert(0, cfg["gguf_py"])
    import gguf
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(A.shape[0]))     # alpha = rank, so the scale is 1
    w.add_description(description)
    w.add_tensor("output.weight.lora_a", np.ascontiguousarray(A, dtype=np.float16))
    w.add_tensor("output.weight.lora_b", np.ascontiguousarray(B, dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hidden", default=os.path.join(lfcore.ROOT, "data", "hidden"))
    ap.add_argument("--groups", default=os.path.join(HERE, "groups.json"),
                    help="groups and tiers; tools/groups_ru.json is the Russian head (Russian + English)")
    ap.add_argument("--out", default=os.path.join(lfcore.ROOT, "data", "head_lora.gguf"))
    ap.add_argument("--lam", type=float, default=0.01, help="ridge penalty relative to the mean eigenvalue")
    ap.add_argument("--ctrl-weight", type=float, default=6.0)
    ap.add_argument("--neg-weight", type=float, default=0.0,
                    help="extra weight on other groups' states that read below zero (0 = plain ridge)")
    ap.add_argument("--irls", type=int, default=3, help="reweighting rounds when --neg-weight is set")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every tier")
    ap.add_argument("--glue", type=float, help="override the latin_glue_lower tier")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--local")
    a = ap.parse_args()
    cfg = lfcore.load_local(a.local)
    with open(a.groups, encoding="utf8") as f:
        G = json.load(f)
    tiers = {k: (v * a.scale if isinstance(v, (int, float)) and k != "latin_soft_factor" else v) for k, v in G["tiers"].items()}
    if a.glue is not None:
        tiers["latin_glue_lower"] = a.glue
    groups = list(G["groups"])
    names = groups + list(G["controls"])
    raws, types = lfcore.read_vocab(lfcore.gguf_reader(cfg))
    infos = [lfcore.token_info(t) for t in raws]

    if a.selftest:
        rng = np.random.default_rng(0)
        d = 2048
        centers = rng.normal(size=(len(names), d)).astype(np.float32)
        def synth(n):
            lab = np.repeat(np.arange(len(names)), n)
            return centers[lab] * 3 + rng.normal(size=(len(lab), d)).astype(np.float32), lab
        X, lab = synth(120)
        Xh, lh = synth(40)
        a.out = os.path.join(lfcore.ROOT, "out", "selftest_head_lora.gguf")
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    else:
        def load(split):
            Xs, ls = [], []
            specs = dict(G["groups"], **G["controls"])
            for j, n in enumerate(names):
                spec = specs[n]
                # "from": the states of another group's file; "langs": only these language editions (needs L)
                srcs = spec.get("from", n)
                for p in [q for src in ([srcs] if isinstance(srcs, str) else srcs)
                          for q in glob.glob(os.path.join(a.hidden, f"{src}.{split}.npz"))]:
                    z = np.load(p)
                    H = z["H"].astype(np.float32)
                    if spec.get("langs"):
                        if "L" not in z:
                            sys.exit(f"{p} has no languages (L): capture it again with this tools/capture_hidden.py")
                        keep = np.isin(z["L"], spec["langs"])
                        H = H[keep]
                    if len(H):
                        Xs.append(H)
                        ls.append(np.full(len(H), j))
            if not Xs:
                sys.exit(f"no hidden states in {a.hidden}: run tools/capture_hidden.py first (needs the GPU)")
            return np.concatenate(Xs), np.concatenate(ls)
        X, lab = load("fit")
        Xh, lh = load("held")
    print(f"fit states {X.shape}, held-out states {Xh.shape}")
    A = fit_detectors(X, lab, names, len(groups), a.lam, a.ctrl_weight, a.neg_weight, a.irls)
    A, rep = calibrate(A, Xh, lh, names, len(groups))
    print(f"{'group':9s} {'gain':>6s} {'own p10':>8s} {'worst other p95':>16s} {'worst other p1':>14s}")
    for n, gain, p10, worst, wn, neg in rep:
        print(f"{n:9s} " + ("   no held-out states" if gain is None else f"{gain:6.2f} {p10:8.2f} {worst:10.2f} ({wn}) {neg:8.2f}"))
    B = np.stack([mask_column(G["groups"][g], tiers, infos, raws, types) for g in groups], axis=1)
    for j, g in enumerate(groups):
        col = B[:, j]
        print(f"  {g:8s} lowers {(col < 0).sum():6d} tokens; strongest {col.min():.1f}")
    desc = (f"Qwen4-35B-A3B head LoRA, rank {len(groups)}: per-group detector (calibrated ridge) x token tiers "
            f"(foreign scripts, glue-aware Latin). Groups: {', '.join(groups)}. Profile: {os.path.basename(a.groups)}"
            + (f", scale {a.scale}" if a.scale != 1.0 else "")
            + (f", negative-tail weight {a.neg_weight}" if a.neg_weight else ""))
    write_lora(a.out, A, B, desc, cfg)
    r = lfcore.gguf_reader(cfg, a.out)
    shapes = {t.name: (t.shape.tolist(), t.tensor_type.name) for t in r.tensors}
    assert shapes["output.weight.lora_a"] == ([2048, len(groups)], "F16"), shapes
    assert shapes["output.weight.lora_b"] == ([len(groups), len(raws)], "F16"), shapes
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**20:.1f} MiB), tensors {shapes}")
    if a.selftest:
        own = [r[2] for r in rep]
        worst = [r[3] for r in rep]
        assert min(own) > 0.7 and max(worst) < 0.3, (own, worst)
        print("selftest OK")


if __name__ == "__main__":
    main()
