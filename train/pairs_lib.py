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


# ---- dataset checks: what a correction changed, at word level -------------------------------------------------------

_TOK = re.compile(r"\s+|[A-Za-z][A-Za-z0-9]*|[^\W\d_A-Za-z]+|\d+|.", re.S)


def tokens(text):
    """Words, numbers, runs of white space and single other characters; a Latin word and a word of another script
    that are written together come out as two tokens."""
    return _TOK.findall(text)


def removed(before, after):
    """The items of `before` that `after` no longer has, each as often as it went missing (lists as multisets)."""
    left = list(after)
    out = []
    for x in before:
        if x in left:
            left.remove(x)
        else:
            out.append(x)
    return out


def word_hunks(rejected, chosen):
    """[(r0, r1, c0, c1), ...] over tokens(rejected) and tokens(chosen): the stretches where the corrected answer
    differs from the answer with the slip. Stretches that differ in white space only are left out."""
    a, b = tokens(rejected), tokens(chosen)
    out = []
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if not "".join(a[a0:a1]).strip() and not "".join(b[b0:b1]).strip():
            continue
        out.append((a0, a1, b0, b1))
    return out


def outside_edits(rejected, chosen, flagged, slack=2):
    """The corrections that are not at a slip: [(text before, text after), ...].

    `flagged` are the fragments the detector reported in the answer with the slip (words, or single characters of a
    foreign script). A stretch counts as "at a slip" when its side in the answer with the slip, widened by `slack`
    words to the left and to the right, holds one of them: the words next to a replaced word may change with it
    (an article, an ending), and that is part of the correction. Everything else is an edit the pair should not
    teach."""
    a, b = tokens(rejected), tokens(chosen)
    words = [i for i, t in enumerate(a) if t.strip()]
    out = []
    for a0, a1, b0, b1 in word_hunks(rejected, chosen):
        before = [k for k, i in enumerate(words) if i < a0]
        after = [k for k, i in enumerate(words) if i >= a1]
        k = min(slack, len(before))
        lo = words[len(before) - k] if k else a0
        k = min(slack, len(after))
        hi = words[after[k - 1]] + 1 if k else a1
        window = "".join(a[lo:hi])
        if not any(f and f in window for f in flagged):
            out.append(("".join(a[a0:a1]), "".join(b[b0:b1])))
    return out


def _size(text):
    return sum(1 for ch in text if not ch.isspace())


def length_ratio(rejected, chosen):
    """Characters of the corrected answer divided by characters of the answer with the slip, white space not
    counted. A little under 1 is normal: a foreign word is often longer than the native one that replaces it."""
    return _size(chosen) / max(1, _size(rejected))


def largest_drop(rejected, chosen):
    """(characters lost, text before, text after) for the stretch that lost most characters, white space not
    counted; (0, "", "") when no stretch got shorter. A correction that deletes a sentence, or a run of foreign
    words together with what they said, shows here; a word replaced by a shorter word does not."""
    a, b = tokens(rejected), tokens(chosen)
    best = (0, "", "")
    for a0, a1, b0, b1 in word_hunks(rejected, chosen):
        x, y = "".join(a[a0:a1]), "".join(b[b0:b1])
        if _size(x) - _size(y) > best[0]:
            best = (_size(x) - _size(y), x, y)
    return best


_LATIN_LETTER = re.compile(r"[A-Za-z]")
_GLOSS = re.compile(r"^\s*[(（]\s*[A-Za-z][A-Za-z0-9 ,./&'-]*[)）]?\s*$")
EDIT_CLASSES = ["capitalised Latin word replaced", "lower-case Latin word replaced", "Latin gloss removed",
                "similar spelling", "different word", "words removed", "words added", "punctuation or digits"]


def edit_class(before, after, latin_native):
    """What kind of change one stretch is, for the changes that are not at a slip the detector reported.

    latin_native: the language is written in Latin script. There a foreign word cannot be told from a native one
    by its letters, so an English word replaced by a native one lands in "different word" together with real
    rewrites; in the other languages it is "... Latin word replaced".
      capitalised Latin word replaced   may be a name written in the script of the answer: read these by hand
      Latin gloss removed               "(Inflation)" after the native term was deleted (languages not written in
                                        Latin script only): not a slip where the detector excuses a word in brackets
      similar spelling                  at least half of the characters stay: a misspelt or glued native word
                                        repaired, an ending changed
      different word                    fewer than half of the characters stay
    """
    b, a = before.strip(), after.strip()
    if not b:
        return "words added"
    if not a:
        return "Latin gloss removed" if not latin_native and _GLOSS.match(b) else "words removed"
    if not any(ch.isalpha() for ch in b + a):
        return "punctuation or digits"
    if not latin_native and _LATIN_LETTER.search(b) and not _LATIN_LETTER.search(a):
        first = _LATIN_LETTER.search(b).group(0)
        return "capitalised Latin word replaced" if first.isupper() else "lower-case Latin word replaced"
    same = difflib.SequenceMatcher(None, b.lower(), a.lower(), autojunk=False).ratio()
    return "similar spelling" if same >= 0.5 else "different word"

