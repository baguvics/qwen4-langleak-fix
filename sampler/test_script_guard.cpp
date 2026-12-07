// Unit tests and a CPU micro-benchmark for script_guard_core.h. No model, no GPU.
//
//   cl /nologo /O2 /EHsc /std:c++17 /utf-8 test_script_guard.cpp /Fe:test_script_guard.exe      (MSVC)
//   g++ -O2 -std=c++17 test_script_guard.cpp -o test_script_guard                                 (GCC / Clang)
//   test_script_guard [vocab.bin]
//
// vocab.bin comes from tools/dump_vocab.py (the real token pieces of a GGUF); with it the benchmark uses the real
// vocabulary size and token classes. Without it only the rule tests run.
#include "script_guard_core.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>

using namespace script_guard;

static int failed = 0, passed = 0;
static const char * vname(verdict v) { return v == V_ALLOW ? "allow" : v == V_SOFT ? "soft" : v == V_FOREIGN ? "foreign" : "hard"; }

static void expect(const char * what, const std::string & ctx, const std::string & piece, verdict want) {
    const state st = analyse(ctx);
    const verdict got = judge(classify(piece, false), st);
    if (got == want) { passed++; return; }
    failed++;
    std::printf("FAIL %s: piece \"%s\" -> %s, expected %s (active %d dom %d last %d quoted %d prev_native %d line_start %d)\n",
                what, piece.c_str(), vname(got), vname(want), st.active, st.dom, st.last, st.quoted, st.prev_native, st.line_start);
}

int main(int argc, char ** argv) {
    const std::string ru = u8"Небо кажется голубым, потому что солнечный свет рассеивается в атмосфере, и синие лучи";
    const std::string el = u8"Ο ουρανός φαίνεται μπλε επειδή το ηλιακό φως διασκορπίζεται στην ατμόσφαιρα και οι μπλε ακτίνες";
    const std::string th = u8"ท้องฟ้าเป็นสีฟ้าเพราะแสงอาทิตย์กระเจิงในชั้นบรรยากาศ และแสงสีฟ้ากระเจิงได้มากกว่า";
    const std::string ja = u8"空が青く見えるのは、太陽の光が大気中で散乱するためです。青い光は波長が短いので";
    const std::string ko = u8"하늘이 파랗게 보이는 이유는 햇빛이 대기 중에서 산란되기 때문입니다. 파란 빛은 파장이 짧아서";
    const std::string de = u8"Der Himmel erscheint blau, weil das Sonnenlicht in der Atmosphäre gestreut wird und das blaue Licht";
    const std::string ar = u8"تبدو السماء زرقاء لأن ضوء الشمس يتشتت في الغلاف الجوي والضوء الأزرق يتشتت أكثر من";
    const std::string hi = u8"आसमान नीला दिखाई देता है क्योंकि सूर्य का प्रकाश वायुमंडल में बिखर जाता है और नीला प्रकाश";

    // Russian / Cyrillic
    expect("ru native", ru, u8" рассеиваются", V_ALLOW);
    expect("ru latin word", ru, " slightly", V_SOFT);
    expect("ru glued latin", ru, "special", V_HARD);
    expect("ru han", ru, u8"的", V_FOREIGN);
    expect("ru han with space", ru, u8" 需要", V_FOREIGN);
    expect("ru mixed piece", ru, u8" lightный", V_HARD);
    expect("ru native ending after latin", ru + " light", u8"ный", V_HARD);
    expect("ru latin continues latin", ru + " Sam", "sung", V_ALLOW);
    expect("ru second latin word", ru + " Samsung", " Galaxy", V_ALLOW);
    expect("ru latin in parentheses", ru + " (", "light", V_ALLOW);
    expect("ru latin word in parentheses", ru + " (flat", " cap", V_ALLOW);
    expect("ru latin in guillemets", ru + u8" «", "Galaxy", V_ALLOW);
    expect("ru latin in inline code", ru + " `", "print", V_ALLOW);
    expect("ru opening bracket piece", ru, " (light", V_ALLOW);
    expect("ru digit token", ru, " 3D", V_ALLOW);
    expect("ru latin at line start", ru + ".\n", "def", V_ALLOW);
    expect("ru latin glued after sentence end", ru + ".", "Many", V_HARD);
    expect("ru domain after latin", ru + " apple.", "com", V_ALLOW);
    expect("ru hyphen part", ru + " Wi", "-Fi", V_ALLOW);
    expect("ru han in guillemets (asked for)", ru + u8" «", u8"谢谢", V_ALLOW);
    expect("ru han continues han", ru + u8" 谢", u8"谢", V_ALLOW);
    expect("ru kana continues han", ru + u8" 東京", u8"タワー", V_ALLOW);
    expect("ru inside code block", ru + "\n```python\nx = ", u8"的", V_ALLOW);
    expect("ru after code block", ru + "\n```python\nx = 1\n```\n" + ru, u8"的", V_FOREIGN);
    expect("ru punctuation", ru, ",", V_ALLOW);
    // Greek
    expect("el native", el, u8" διασκορπίζονται", V_ALLOW);
    expect("el latin word", el, " however", V_SOFT);
    expect("el han", el, u8"行动", V_FOREIGN);
    expect("el arabic", el, u8" تحت", V_FOREIGN);
    expect("el cyrillic", el, u8"уй", V_FOREIGN);
    // Arabic, Hindi
    expect("ar latin word", ar, " simply", V_SOFT);
    expect("ar glued latin", ar, "light", V_HARD);
    expect("hi han", hi, u8"的", V_FOREIGN);
    expect("hi native", hi, u8" अधिक", V_ALLOW);
    // Thai: no spaces, so a Latin piece after Thai text is gated by the margin, not removed outright
    expect("th native", th, u8"มาก", V_ALLOW);
    expect("th glued latin", th, "ahrain", V_SOFT);
    expect("th han", th, u8"病", V_FOREIGN);
    // Japanese: kana and Han are one family
    expect("ja han", ja, u8"散乱", V_ALLOW);
    expect("ja kana", ja, u8"されやすい", V_ALLOW);
    expect("ja hangul", ja, u8"한", V_FOREIGN);
    expect("ja latin word", ja, " flourish", V_SOFT);
    // Korean: particles attach to Latin names
    expect("ko particle after latin", ko + " iPhone", u8"을", V_ALLOW);
    expect("ko han", ko, u8"具体", V_FOREIGN);
    expect("ko latin word", ko, " kind", V_SOFT);
    // German: Latin is native, other scripts are gated
    expect("de native", de, " however", V_ALLOW);
    expect("de han", de, u8"几个", V_FOREIGN);
    expect("de cyrillic", de, u8" также", V_FOREIGN);
    expect("de han in quotes (asked for)", de + u8" „", u8"谢谢", V_ALLOW);
    // no dominant script yet
    expect("empty context", "", u8"的", V_ALLOW);
    expect("short context", u8"Да.", " ok", V_ALLOW);

    {   // the incremental tracker keeps an open code block across trimming of the tail
        tracker tr;
        tr.push(ru + "\n```python\n");
        for (int i = 0; i < 400; i++) tr.push("x = 1  # comment\n");
        const bool inside = !tr.get().active;
        tr.push("```\n");
        for (int i = 0; i < 3; i++) tr.push(ru + " ");
        const state st = tr.get();
        if (inside && st.active && st.dom == S_CYRILLIC) passed++; else { failed++; std::printf("FAIL tracker: inside %d active %d dom %d\n", inside, st.active, st.dom); }
    }
    {   // a control token starts a new segment: English reasoning or an English prompt does not gate a Russian answer
        tracker tr;
        tr.push(de + " " + de);
        const bool gated = judge(classify(u8"Небо", false), tr.get()) == V_FOREIGN;
        tr.boundary();
        tr.push("\n\n");
        const bool free_start = judge(classify(u8"Небо", false), tr.get()) == V_ALLOW;
        tr.push(ru);
        const bool guarded_again = judge(classify(u8"的", false), tr.get()) == V_FOREIGN;
        if (gated && free_start && guarded_again) passed++; else { failed++; std::printf("FAIL boundary: %d %d %d\n", gated, free_start, guarded_again); }
    }
    {   // the role word a chat template puts after the turn token is not text
        const char * roles[] = { "assistant\n", "model\n", "assistant\n\n", "ai:\n" };
        for (const char * role : roles) {
            tracker tr;
            tr.push(de);
            tr.boundary();
            tr.push(role);
            const state st = tr.get();
            const bool free_start = !st.active && judge(classify(u8"Небо", false), st) == V_ALLOW && judge(classify(u8"ท้องฟ้า", false), st) == V_ALLOW;
            tr.push(ru);
            const bool guarded = judge(classify(u8"的", false), tr.get()) == V_FOREIGN && judge(classify("special", false), tr.get()) == V_HARD;
            if (free_start && guarded) passed++; else { failed++; std::printf("FAIL role word \"%s\": %d %d\n", role, free_start, guarded); }
        }
        // split over several tokens, as a tokenizer would deliver it
        tracker tr;
        tr.boundary();
        tr.push("ass"); tr.push("istant"); tr.push("\n");
        const bool split_ok = !tr.get().active;
        // no newline after the control token: only the first 24 bytes are ignored, then the guard works
        tracker tr2;
        tr2.boundary();
        tr2.push(ru);
        const state st2 = tr2.get();
        const bool bounded = st2.active && st2.dom == S_CYRILLIC && judge(classify(u8"的", false), st2) == V_FOREIGN;
        if (split_ok && bounded) passed++; else { failed++; std::printf("FAIL segment start: %d %d\n", split_ok, bounded); }
    }
    std::printf("rule tests: %d passed, %d failed\n", passed, failed);

    // margin behaviour on a tiny logit vector
    {
        std::vector<token_info> info = { classify(u8" слово", false), classify(" word", false), classify(u8"的", false), classify("glue", false) };
        std::vector<std::pair<float, int>> scratch;
        params p;
        const vocab_classes vc = make_classes(info);
        const state st = analyse(ru);
        float a[4] = { 1.0f, 2.0f, 9.0f, 9.5f };   // Latin word +1 over native: removed; Han +8: kept (confident); glue: removed
        apply([&](size_t i) -> float & { return a[i]; }, [](size_t i) { return i; }, 4, vc, st, p, scratch);
        const bool ok = a[0] == 1.0f && std::isinf(a[1]) && a[2] == 9.0f && std::isinf(a[3]);
        float b[4] = { 1.0f, 4.0f, 3.0f, 0.0f };   // Latin word +3 over native: kept (a name); Han +2: removed
        apply([&](size_t i) -> float & { return b[i]; }, [](size_t i) { return i; }, 4, vc, st, p, scratch);
        const bool ok2 = b[1] == 4.0f && std::isinf(b[2]) && std::isinf(b[3]);
        std::printf("margin tests: %s\n", ok && ok2 ? "passed" : "FAILED");
        if (!(ok && ok2)) failed++;
    }

    if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary);
        uint32_t n = 0;
        f.read((char *) &n, 4);
        std::vector<token_info> info(n);
        size_t risky = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint8_t type; uint16_t len;
            f.read((char *) &type, 1); f.read((char *) &len, 2);
            std::string piece(len, '\0');
            f.read(&piece[0], len);
            info[i] = classify(piece, type == 3);
            risky += info[i].risky();
        }
        if (!f) { std::printf("could not read %s\n", argv[1]); return 2; }
        const vocab_classes vc = make_classes(info);
        std::printf("vocabulary: %u tokens, %zu with letters, %zu classes\n", n, risky, vc.reps.size());
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        struct item { int32_t id; float logit; float p; };   // same layout as llama_token_data
        std::vector<item> cur(n);
        std::vector<std::pair<float, int>> scratch;
        params p;
        // Three logit shapes. "sharp": a few hundred candidates stand far above the rest, as in a real model (fast path).
        // "peaked": every token the context allows is favoured a little, so thousands are near the top (slow path).
        // "flat": random logits, the worst case.
        const std::string ctxs[] = { ru, el, th, ja, de };
        for (int peaked = 2; peaked >= 0; peaked--) {
            std::printf("%s logits:\n", peaked == 2 ? "sharp" : peaked ? "peaked" : "flat (worst case)");
            for (const auto & ctx : ctxs) {
                const state st = analyse(ctx + ctx + ctx);
                std::vector<float> boost(n, 0.0f);
                if (peaked == 1) for (uint32_t i = 0; i < n; i++) if (judge(info[i], st) == V_ALLOW) boost[i] = 8.0f;
                if (peaked == 2) {   // 300 tokens far above the rest, four in five of them allowed
                    int ok = 0, bad = 0;
                    for (uint32_t i = 7; i < n && (ok < 240 || bad < 60); i += 97) {
                        const bool allowed = judge(info[i], st) == V_ALLOW;
                        if (allowed && ok < 240) { boost[i] = 26.0f; ok++; } else if (!allowed && bad < 60) { boost[i] = 25.0f; bad++; }
                    }
                }
                const int iters = 300;
                double us_state = 0, us_apply = 0; long removed = 0;
                for (int it = 0; it < iters; it++) {
                    for (uint32_t i = 0; i < n; i++) cur[i] = { (int32_t) i, nd(rng) + boost[i], 0.0f };
                    auto t0 = std::chrono::steady_clock::now();
                    const state st2 = analyse(ctx + ctx + ctx);
                    auto t1 = std::chrono::steady_clock::now();
                    removed += apply([&](size_t i) -> float & { return cur[i].logit; }, [&](size_t i) { return (size_t) cur[i].id; }, n, vc, st2, p, scratch);
                    auto t2 = std::chrono::steady_clock::now();
                    us_state += std::chrono::duration<double, std::micro>(t1 - t0).count();
                    us_apply += std::chrono::duration<double, std::micro>(t2 - t1).count();
                }
                std::printf("  dominant script %2d: state %.1f us + apply %.1f us per token, %.1f tokens removed per step\n",
                            st.dom, us_state / iters, us_apply / iters, (double) removed / iters);
            }
        }
    }
    return failed ? 1 : 0;
}
