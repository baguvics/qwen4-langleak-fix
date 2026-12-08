"""python train/test_pairs_lib.py   (no dependencies)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs_lib import (EDIT_CLASSES, build_example, diff_hunks, edit_class, largest_drop, length_ratio, lost_names, name_tokens, outside_edits, removed,  # noqa: E402
                       split_holdout, tokens, word_hunks)


def main():
    assert name_tokens("в Zoom-встрече и на YouTube, с LED и iPhone") == ["Zoom", "YouTube", "LED", "iPhone"]
    assert name_tokens("неоникотинOIDных, newPositions, Changing, specialный, CO2") == []     # glued or plain slips
    assert name_tokens("मैं WhatsApp पर") == ["WhatsApp"]
    assert lost_names("TikTok, Instagram и Telegram", "TikTok, Instagram и Телеграм") == ["Telegram"]
    assert lost_names("лампы LED и LED", "лампы LED и светодиоды") == ["LED"]
    assert lost_names("он сказал Maybe да", "он сказал может да") == []
    assert diff_hunks([1, 2, 3], [1, 2, 3]) == []
    assert diff_hunks([1, 2, 9, 4], [1, 2, 7, 8, 4]) == [(2, 3, 2, 4)]                  # one token replaced by two
    assert diff_hunks([1, 9, 3, 6, 8, 5], [1, 2, 3, 6, 4, 5]) == [(1, 2, 1, 2), (4, 5, 4, 5)]   # two separate slips
    assert diff_hunks([1, 2, 4], [1, 2, 3, 4]) == [(2, 3, 2, 4)]                        # deletion: widened to the right
    assert diff_hunks([1, 2], [1, 2, 3]) == [(1, 2, 1, 3)]                              # at the end: widened to the left
    assert diff_hunks([], [5]) == []                                                    # nothing to score on one side
    assert diff_hunks([7, 1], [8, 1]) == [(0, 1, 0, 1)]
    for c, r in (([1, 2, 4, 5, 6], [1, 2, 3, 4, 9, 6]), ([1, 5, 2, 3], [1, 2, 9, 3])):  # stretches never overlap
        h = diff_hunks(c, r)
        assert all(a[1] <= b[0] and a[3] <= b[2] for a, b in zip(h, h[1:])), h
        assert all(a < b and x < y for a, b, x, y in h), h

    ex, why = build_example([10, 11], [1, 2, 9, 4], [1, 2, 7, 8, 4], eos_id=99, max_len=64)
    assert why is None
    assert ex["chosen"] == [10, 11, 1, 2, 9, 4, 99] and ex["rejected"] == [10, 11, 1, 2, 7, 8]
    assert ex["answer_start"] == 2 and ex["hunks_c"] == [(4, 5)] and ex["hunks_r"] == [(4, 6)]
    assert ex["chosen"][:ex["hunks_c"][0][0]] == ex["rejected"][:ex["hunks_r"][0][0]]   # same context before the first one
    assert build_example([10], [1, 2], [1, 2], 99, 64) == (None, "identical")
    assert build_example([10] * 60, [1, 2, 9, 4], [1, 2, 7, 4], 99, 64) == (None, "too long")

    rows = [dict(lang="de", n=i) for i in range(100)]
    train, held = split_holdout(rows)
    assert len(held) == 16 and len(train) == 84
    assert sorted(r["n"] for r in split_holdout(list(reversed(rows)))[1]) == sorted(r["n"] for r in held)
    train, held = split_holdout(rows + [dict(r, seed=1) for r in rows])               # two seeds: prompts stay together
    assert len(held) == 32 and not {r["n"] for r in held} & {r["n"] for r in train}

    # dataset checks
    assert tokens("в Zoom-встрече") == ["в", " ", "Zoom", "-", "встрече"]
    assert tokens("сборa 花期") == ["сбор", "a", " ", "花期"]                              # a glued Latin letter is its own token
    assert removed(["a", "b", "a", "c"], ["a", "c"]) == ["b", "a"] and removed([], ["x"]) == []
    r, c = "Das ist maybe ein guter Plan.", "Das ist vielleicht ein guter Plan."
    assert [("".join(tokens(r)[a0:a1]), "".join(tokens(c)[b0:b1])) for a0, a1, b0, b1 in word_hunks(r, c)] == [("maybe", "vielleicht")]
    assert word_hunks("ein  Plan", "ein Plan") == []                                    # white space only
    assert outside_edits(r, c, ["maybe"]) == []
    # the neighbour of a replaced word may change with it; a change far from any slip may not
    r, c = "Das ist a good Plan, den wir morgen besprechen werden.", "Das ist ein guter Plan, den wir heute besprechen."
    assert outside_edits(r, c, ["good"]) == [("morgen", "heute"), (" werden", "")]
    assert outside_edits(r, c, ["good"], slack=0) == [("a", "ein"), ("morgen", "heute"), (" werden", "")]
    assert outside_edits("x 也 y", "x y", ["也"]) == [] and outside_edits("x 也 y", "x y", []) == [("也 ", "")]
    assert length_ratio("ab cd ef gh", "ab cd ef") == 0.75 and length_ratio("", "") == 0
    assert largest_drop("Gut. This matters a lot, really. Danke!", "Gut. Danke!") == (23, ". This matters a lot, really", "")
    assert largest_drop("ein memory Test", "ein Speicher Test") == (0, "", "")          # replaced by a longer word
    assert largest_drop("x participating y", "x 참여 y")[0] == 11
    assert edit_class("Lotte건설", "롯데건설", False) == "capitalised Latin word replaced"
    assert edit_class("memory", "память", False) == "lower-case Latin word replaced"
    assert edit_class(" (Inflation)", "", False) == "Latin gloss removed" and edit_class(" (CPI)", "", False) == "Latin gloss removed"
    assert edit_class(")", "", False) == "words removed" and edit_class(" werden", "", True) == "words removed"
    assert edit_class("ночю", "ночью", False) == "similar spelling" and edit_class("money", "Geld", True) == "different word"
    assert edit_class("", " памяти", False) == "words added" and edit_class("1.", "1)", True) == "punctuation or digits"
    assert set(EDIT_CLASSES) >= {edit_class(x, y, z) for x, y, z in (("a", "b", True), ("A b", "в", False), ("", "x", True))}
    print("pairs_lib: all tests passed")


if __name__ == "__main__":
    main()
