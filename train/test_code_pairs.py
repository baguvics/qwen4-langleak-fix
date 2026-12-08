"""Tests of train/code_pairs.py. No dependencies: python -X utf8 train/test_code_pairs.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_pairs as cp  # noqa: E402

F = "`" * 3
GOOD_RU = f"""Вот функция:

{F}python
def count_words(text):
    # считаем слова
    result = {{}}
    for word in text.split():
        if word in result:
            result[word] += 1
        else:
            result[word] = 1
    return result

print(count_words("раз два раз"))
{F}

Функция `count_words` проходит по словам и возвращает словарь.
"""
BAD_RU = GOOD_RU.replace("for word in text.split():", "for word в text.split():")
NAME_RU = GOOD_RU.replace("count_words", "подсчёт")
JS_TH = f"""{F}javascript
// รวมตัวเลขทั้งหมด
function sum(numbers) {{
  let total = 0;
  for (const n of numbers) {{ total += n; }}  /* บวกทีละตัว */
  return total;
}}
console.log(sum([1, 2, 3]), "ผลรวม");
{F}
"""
HTML_EL = f"""{F}html
<!-- σχόλιο -->
<h1 title="τίτλος">Καλημέρα</h1>
<ul><li>ένα</li></ul>
{F}
"""
DIAGRAM = f"""{F}
Запрос → Индекс → Ответ
{F}
"""
BASH_AR = f"""{F}bash
#!/bin/bash
# عد الأسطر
for f in *.txt; do
  echo "$f: $(wc -l < "$f") سطر"   # طباعة
done
echo ${{#files[@]}}
{F}
"""


def test_legit():
    assert cp.legit(GOOD_RU) == (True, [])
    ok, why = cp.legit(BAD_RU)
    assert not ok and any("does not parse" in x for x in why) and any("outside ASCII" in x for x in why)
    ok, why = cp.legit(NAME_RU)      # valid Python, but a function named in Russian
    assert not ok and len(why) == 1 and "outside ASCII" in why[0]
    assert cp.legit(JS_TH)[0], cp.legit(JS_TH)
    assert not cp.legit(JS_TH.replace("return total", "คืนค่า total"))[0]
    assert cp.legit(HTML_EL)[0], cp.legit(HTML_EL)
    assert not cp.legit(HTML_EL.replace("<ul>", "<λίστα>"))[0]
    assert cp.legit(DIAGRAM)[0] and not cp.has_code(DIAGRAM)
    assert cp.legit(BASH_AR)[0], cp.legit(BASH_AR)
    assert not cp.legit(BASH_AR.replace("done", "تم"))[0]
    assert cp.has_code(GOOD_RU) and cp.has_code(JS_TH)


def test_corrupt_and_restore():
    prompt = "Напиши на Python функцию, которая считает, сколько раз каждое слово встречается в тексте."
    kinds = set()
    for i in range(40):
        got = cp.corrupt("ru", prompt, GOOD_RU, f"ru:1001:{i}")
        assert got, i
        rejected, kind, changes = got
        kinds.add(kind)
        assert rejected != GOOD_RU and not cp.legit(rejected)[0] and changes
        # prose, comments and strings are never touched
        assert "# считаем слова" in rejected and "раз два раз" in rejected and "Вот функция:" in rejected
        if kind == "synthetic_both":
            assert "count_words(" not in rejected.split(F)[1] and cp.restore("ru", rejected) is None
        elif kind == "synthetic_keyword":
            back = cp.restore("ru", rejected)
            assert back and back[0] == GOOD_RU, (changes, back)
        else:
            assert "count_words" not in cp.SPAN.sub("", rejected.split(F)[1])
    assert kinds == {"synthetic_keyword", "synthetic_name", "synthetic_both"}, kinds
    assert cp.corrupt("ru", prompt, GOOD_RU, "k") == cp.corrupt("ru", prompt, GOOD_RU, "k")     # deterministic
    # Thai: no word of the request is used as a name (the script has no spaces), keywords only
    got = cp.corrupt("th", "เขียนฟังก์ชัน", JS_TH, "th:1")
    assert got and got[1] == "synthetic_keyword" and not cp.legit(got[0])[0]
    # German: a result that still passes is never returned
    for i in range(20):
        got = cp.corrupt("de", "Schreibe eine Funktion", GOOD_RU, f"de:{i}")
        assert got is None or not cp.legit(got[0])[0]
    assert cp.restore("ru", GOOD_RU) is None
    assert cp.restore("ru", BAD_RU)[0] == GOOD_RU
    assert cp.restore("ru", GOOD_RU.replace("if word in result:", "если word in result:"))[0] == GOOD_RU


def test_keep_code_and_slips():
    rejected = GOOD_RU.replace("возвращает словарь", "возвращает dictionary 字典")
    chosen = GOOD_RU
    assert cp.keep_code(rejected, rejected.replace("字典", "")) == []
    assert cp.keep_code(GOOD_RU, GOOD_RU.replace("# считаем слова", "# считаем все слова")) == ["a code span changed"]
    assert cp.keep_code(GOOD_RU, GOOD_RU.replace("`count_words`", "`подсчёт`")) == ["a code span changed"]
    lost = cp.keep_code("Откройте файл README и запустите pip install", "Откройте файл и запустите пип install")
    assert lost and "README" in lost[0] and "pip" in lost[0]
    # identifiers of the answer's own code named in the prose are not slips
    an = dict(cjk=[], other=[], glued=[], latin_mid=["result"], latin_lower=["result", "dictionary"], english=[])
    assert cp.prose_slips(an, GOOD_RU + " Словарь result.") == {"latin_lower": ["dictionary"]}
    assert cp.prose_slips(dict(cjk=["字"], latin_lower=["word"]), chosen) == {"cjk": ["字"]}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
