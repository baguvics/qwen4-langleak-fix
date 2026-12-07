"""Pure helpers for the preference training: no torch, no model. Tested by train/test_pairs_lib.py.

A training example is built from three token lists: the prompt (chat template up to the place where the answer starts),
the chosen answer and the rejected answer. The two answers differ in a few places only, so the preference term of the
loss is computed on the tokens that differ and nowhere else.
"""
import difflib
import os
import re

_LATIN_WORD = re.compile(r"(?<![^\W\d_])[A-Za-z][A-Za-z0-9]*(?![^\W\d_])")
_NAMES = None


def known_names():
    """The names of train/names.txt."""
    global _NAMES
    if _NAMES is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "names.txt")
        with open(path, encoding="utf8") as f:
            _NAMES = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    return _NAMES


def name_tokens(text):
    """Latin words that look like a name and not like a slip: a listed product or company, an UpperCamelCase word
    (YouTube, HelloTalk) or an all-caps word of 2 to 6 letters (LED, FOMO). Only whole words count: a Latin stretch
    glued to letters of another script is a slip, whatever its case. The rule is deliberately broad; it also catches
    a shouted slip like "ALWAYS", and the pair builder then drops that pair, which costs a pair and nothing else."""
    out = []
    for m in _LATIN_WORD.finditer(text):
        w = m.group()
        camel = w[0].isupper() and any(c.isupper() for c in w[1:]) and any(c.islower() for c in w)
        caps = w.isalpha() and w.isupper() and 2 <= len(w) <= 6
        if w in known_names() or camel or caps:
            out.append(w)
    return out


def lost_names(rejected, chosen):
    """Names of the answer with the slip that the corrected answer no longer has (each as often as it went missing).
    A correction that rewrites or drops a name is not a correction of a slip, so such a pair must not be trained on."""
    left = list(name_tokens(chosen))
    lost = []
    for w in name_tokens(rejected):
        if w in left:
            left.remove(w)
        else:
            lost.append(w)
    return lost


def diff_hunks(chosen, rejected):
    """Return [(c_start, c_end, r_start, r_end), ...]: the stretches where the two token lists differ.

    When one side of a stretch is empty (a pure deletion or insertion) it is widened by one token so that both sides
    have something to score: to the right if possible, otherwise to the left. Returns [] for identical lists.
    """
    hunks = []
    n_c, n_r = len(chosen), len(rejected)
    for tag, c0, c1, r0, r1 in difflib.SequenceMatcher(None, chosen, rejected, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if c0 == c1 or r0 == r1:
            if c1 < n_c and r1 < n_r:
                c1, r1 = c1 + 1, r1 + 1
            elif c0 > 0 and r0 > 0:
                c0, r0 = c0 - 1, r0 - 1
            else:
                continue
        if hunks and (c0 <= hunks[-1][1] or r0 <= hunks[-1][3]):     # touches the previous stretch: merge
            p = hunks.pop()
            c0, r0 = p[0], p[2]
        hunks.append((c0, c1, r0, r1))
    return hunks


def build_example(prompt_ids, chosen_ids, rejected_ids, eos_id, max_len):
    """Return (example, None), or (None, reason) when the pair cannot be used.

    chosen:    prompt + chosen + eos, labels on the answer and the eos
    rejected:  prompt + rejected up to the end of its last differing stretch (the rest is not needed for the loss)
    hunks_c / hunks_r: [first, last) positions of every differing stretch inside each sequence
    Pairs longer than max_len are dropped, never truncated: truncation could cut a stretch.
    """
    hunks = diff_hunks(list(chosen_ids), list(rejected_ids))
    if not hunks:
        return None, "identical"
    p = len(prompt_ids)
    chosen = list(prompt_ids) + list(chosen_ids) + [eos_id]
    rejected = list(prompt_ids) + list(rejected_ids[:hunks[-1][3]])
    if len(chosen) > max_len or len(rejected) > max_len:
        return None, "too long"
    return dict(chosen=chosen, rejected=rejected, answer_start=p,
                hunks_c=[(p + a, p + b) for a, b, _, _ in hunks],
                hunks_r=[(p + a, p + b) for _, _, a, b in hunks]), None


def split_holdout(rows, share=0.05, minimum=16):
    """Deterministic split by a hash of language and prompt number, the same on every machine.

    All answers to one prompt (several seeds) land on the same side, so no held-out prompt is seen in training.
    """
    import zlib
    prompts = sorted({(r["lang"], r["n"]) for r in rows}, key=lambda k: zlib.crc32(f"{k[0]}:{k[1]}".encode()))
    k = min(len(prompts) // 2, max(minimum, int(len(prompts) * share)))
    held = set(prompts[:k])
    return ([r for r in rows if (r["lang"], r["n"]) not in held], [r for r in rows if (r["lang"], r["n"]) in held])
