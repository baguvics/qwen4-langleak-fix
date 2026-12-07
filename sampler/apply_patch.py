"""Add the script_guard sampler to a llama.cpp source tree.

  python -X utf8 sampler/apply_patch.py /path/to/llama.cpp          # patch (idempotent, keeps .orig copies)
  python -X utf8 sampler/apply_patch.py /path/to/llama.cpp --check  # only report whether the anchors are found

It copies script_guard_core.h into common/, inserts the glue from script-guard.inc into common/sampling.cpp, and adds
three request fields to the server: "script_guard" (bool), "script_guard_margin", "script_guard_foreign_margin".
Then build llama-server as usual. Use a copy or a fresh clone of the source, not a tree you build other things from.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1]
check = "--check" in sys.argv[2:]
ok = True

H_OLD = "    bool backend_sampling = false;\n"
H_NEW = ("    bool backend_sampling = false;\n\n"
         "    bool  script_guard                = false; // remove tokens that switch the script in the middle of a sentence\n"
         "    float script_guard_margin         = 2.5f;  // a Latin word after a native word passes above this logit margin\n"
         "    float script_guard_foreign_margin = 4.0f;  // the same for a switch to another non-Latin script\n")
CPP_INIT = "struct common_sampler * common_sampler_init(\n"
CPP_OLD = ("        if (!merged.empty()) {\n"
           "            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));\n"
           "        }\n    }\n")
CPP_NEW = CPP_OLD + ("\n    if (params.script_guard) {\n"
                     "        samplers.push_back(script_guard_init(vocab, params.script_guard_margin, params.script_guard_foreign_margin));\n"
                     "    }\n")
S_OLD = '    add((new field_bool("backend_sampling", params.sampling.backend_sampling))'
S_NEW = ('    add((new field_bool("script_guard", params.sampling.script_guard))\n'
         '        ->set_desc("Remove tokens that switch the script in the middle of a sentence (context-aware)"));\n\n'
         '    add((new field_num("script_guard_margin", params.sampling.script_guard_margin))\n'
         '        ->set_desc("script_guard: a Latin word after a native word is kept when it beats every allowed token by this many logits"));\n\n'
         '    add((new field_num("script_guard_foreign_margin", params.sampling.script_guard_foreign_margin))\n'
         '        ->set_desc("script_guard: the same margin for a switch to another non-Latin script"));\n\n' + S_OLD)


def edit(rel, pairs, mark):
    global ok
    p = os.path.join(src, rel)
    s = open(p, encoding="utf8").read()
    if mark in s:
        if check or not os.path.exists(p + ".orig"):
            print("already patched:", rel)
            return
        s = open(p + ".orig", encoding="utf8").read()   # patch again from the saved original, so updates of the guard land
    for old, _ in pairs:
        if s.count(old) != 1:
            print(f"ANCHOR NOT FOUND ({s.count(old)} matches) in {rel}: {old.strip()[:70]!r}")
            ok = False
            return
    if check:
        print("anchors found:", rel)
        return
    if not os.path.exists(p + ".orig"):
        shutil.copy(p, p + ".orig")
    for old, new in pairs:
        s = s.replace(old, new)
    if open(p, encoding="utf8").read() == s:
        print("up to date:", rel)   # leave the timestamp alone, so nothing is rebuilt for it
        return
    open(p, "w", encoding="utf8", newline="\n").write(s)
    print("patched:", rel)


inc = open(os.path.join(HERE, "script-guard.inc"), encoding="utf8").read()
edit("common/common.h", [(H_OLD, H_NEW)], "script_guard")
edit("common/sampling.cpp", [(CPP_INIT, inc + "\n" + CPP_INIT), (CPP_OLD, CPP_NEW)], "script_guard_init")
edit("tools/server/server-schema.cpp", [(S_OLD, S_NEW)], "script_guard")
if ok and not check:
    dst = os.path.join(src, "common", "script_guard_core.h")
    new_core = open(os.path.join(HERE, "script_guard_core.h"), "rb").read()
    if not os.path.exists(dst) or open(dst, "rb").read() != new_core:
        open(dst, "wb").write(new_core)
        print("copied: common/script_guard_core.h")
sys.exit(0 if ok else 1)
