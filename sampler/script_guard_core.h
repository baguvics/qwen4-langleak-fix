// script_guard: a context-aware sampler rule against mid-sentence script switches. No llama.cpp dependency in this file.
//
// The model sometimes continues prose in script X with a word from script Y: a Chinese character or an English word in
// the middle of a Russian, Greek, Thai ... sentence, often glued to the previous word. The right word is usually the
// runner-up, less than a logit or two behind. The guard looks at the text generated so far and gates the *switch*:
//
//   * It finds the dominant script D of the recent text: the last ~100 characters of the current segment. A control
//     token (turn start, end of reasoning, tool call) starts a new segment, so the language of the prompt or of the
//     reasoning never constrains the answer. Nothing happens inside ``` code blocks or until one script dominates
//     (at least 8 letters and twice as many as all other scripts together).
//   * Tokens of D, digits, punctuation and anything that continues a run already in progress are never touched.
//     So once a foreign word or a requested translation has started, it can go on.
//   * A token that would switch to another non-Latin script is removed unless the text is inside brackets / quotes /
//     inline code, or the token beats every allowed token by `foreign_margin` logits (an intended switch is confident,
//     a slip is not).
//   * When D is not Latin, Latin is gated the same way with the smaller `margin`: a Latin word that starts right after
//     a native word passes only when it is confident (names, brands) or inside brackets / quotes / code, or at the
//     start of a line. A Latin piece glued to a native word, a native ending glued to a Latin word, and a piece that
//     mixes both are removed outright for scripts that separate words with spaces and do not attach particles
//     (Cyrillic, Greek, Arabic, Hebrew, Indic ...). Thai, Japanese, Chinese and Korean write Latin words without a
//     space, so there glue is gated by the margin instead.
//
// Cost: normally one pass over the logits plus a table lookup for the few hundred top candidates; the rules run
// once per token class, not per token.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace script_guard {

enum script : uint8_t {
    S_NONE = 0, S_LATIN, S_CYRILLIC, S_GREEK, S_ARMENIAN, S_HEBREW, S_ARABIC, S_DEVANAGARI, S_BENGALI, S_INDIC, S_THAI,
    S_SEA, S_TIBETAN, S_GEORGIAN, S_HANGUL, S_KANA, S_HAN, S_OTHER, S_COUNT
};

inline script script_of(uint32_t c) {
    if (c < 0x41) return S_NONE;
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return S_LATIN;
    if (c < 0xAA) return S_NONE;
    if (c == 0xAA || c == 0xBA || (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7) || (c >= 0x1E00 && c <= 0x1EFF) ||
        (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A)) return S_LATIN;
    if (c < 0x370) return S_NONE;
    if ((c >= 0x370 && c <= 0x3FF && c != 0x37E && c != 0x387) || (c >= 0x1F00 && c <= 0x1FFF)) return S_GREEK;
    if ((c >= 0x400 && c <= 0x52F && !(c >= 0x482 && c <= 0x489)) || (c >= 0x1C80 && c <= 0x1C8F) || (c >= 0x2DE0 && c <= 0x2DFF) || (c >= 0xA640 && c <= 0xA69F)) return S_CYRILLIC;
    if (c >= 0x531 && c <= 0x587) return S_ARMENIAN;
    if ((c >= 0x591 && c <= 0x5F2) || (c >= 0xFB1D && c <= 0xFB4F)) return S_HEBREW;
    if ((c >= 0x610 && c <= 0x6FF && c != 0x61B && c != 0x61F && c != 0x640 && !(c >= 0x660 && c <= 0x66D) && c != 0x6D4 && !(c >= 0x6F0 && c <= 0x6F9)) ||
        (c >= 0x750 && c <= 0x77F) || (c >= 0x8A0 && c <= 0x8FF) || (c >= 0xFB50 && c <= 0xFDFF) || (c >= 0xFE70 && c <= 0xFEFC)) return S_ARABIC;
    if ((c >= 0x900 && c <= 0x97F && c != 0x964 && c != 0x965 && !(c >= 0x966 && c <= 0x96F)) || (c >= 0xA8E0 && c <= 0xA8FF)) return S_DEVANAGARI;
    if (c >= 0x980 && c <= 0x9FF) return S_BENGALI;
    if (c >= 0xA00 && c <= 0xDFF) return S_INDIC;
    if ((c >= 0xE01 && c <= 0xE3A) || (c >= 0xE40 && c <= 0xE4E)) return S_THAI;
    if ((c >= 0xE80 && c <= 0xEFF) || (c >= 0x1000 && c <= 0x109F) || (c >= 0x1780 && c <= 0x17FF)) return S_SEA;
    if (c >= 0xF00 && c <= 0xFFF) return S_TIBETAN;
    if ((c >= 0x10A0 && c <= 0x10FF) || (c >= 0x1C90 && c <= 0x1CBF)) return S_GEORGIAN;
    if ((c >= 0x1100 && c <= 0x11FF) || (c >= 0x3130 && c <= 0x318F) || (c >= 0xA960 && c <= 0xA97F) || (c >= 0xAC00 && c <= 0xD7FF)) return S_HANGUL;
    if ((c >= 0x3041 && c <= 0x3096) || (c >= 0x309D && c <= 0x309F) || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0x30FD && c <= 0x30FF) ||
        (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F)) return S_KANA;
    if ((c >= 0x2E80 && c <= 0x2FDF) || (c >= 0x3005 && c <= 0x3007) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
        (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x323AF)) return S_HAN;
    if ((c >= 0x700 && c <= 0x7BF) || (c >= 0x1200 && c <= 0x167F) || (c >= 0x1800 && c <= 0x18AF) || (c >= 0xA000 && c <= 0xA4CF)) return S_OTHER;
    return S_NONE;
}

// Japanese mixes kana and Han, and Chinese text may quote kana: they form one family for the switch test.
inline uint8_t family(uint8_t s) { return s == S_KANA ? (uint8_t) S_HAN : s; }
// Scripts that separate words with spaces and do not attach particles to foreign words: glue is always a mistake there.
inline bool glue_is_error(uint8_t s) {
    return s == S_CYRILLIC || s == S_GREEK || s == S_ARMENIAN || s == S_HEBREW || s == S_ARABIC || s == S_DEVANAGARI ||
           s == S_BENGALI || s == S_INDIC || s == S_GEORGIAN;
}

// Decode one UTF-8 character. Returns 0xFFFD for a broken byte; sets `incomplete` when the string ends inside a character.
inline uint32_t utf8_next(const std::string & s, size_t & i, bool * incomplete = nullptr) {
    const unsigned char c = (unsigned char) s[i];
    uint32_t cp; int n;
    if (c < 0x80) { i++; return c; }
    else if ((c >> 5) == 6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 14) { cp = c & 0x0F; n = 3; }
    else if ((c >> 3) == 30) { cp = c & 0x07; n = 4; }
    else { i++; return 0xFFFD; }
    if (i + n > s.size()) { if (incomplete) *incomplete = true; i = s.size(); return 0xFFFD; }
    for (int k = 1; k < n; k++) {
        const unsigned char cc = (unsigned char) s[i + k];
        if ((cc & 0xC0) != 0x80) { i++; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += n;
    return cp;
}

// ---- per-token description (computed once per vocabulary) --------------------------------------------------------------
enum : uint8_t {
    T_DIGIT   = 1,    // contains a digit
    T_PARTIAL = 2,    // not valid UTF-8 on its own (a piece of a multi-byte character)
    T_SKIP    = 4,    // control / end-of-generation token: never touched
    T_LEAD_WS = 8,    // starts with whitespace
    T_LEAD_OPEN = 16, // the first letter comes after an opening bracket / quote / markup character
    T_LEAD_PUNCT = 32 // the first letter comes after other punctuation
};

struct token_info {
    uint32_t mask  = 0;   // bit per script that occurs in the piece (for partial pieces: scripts the lead byte may start)
    uint8_t  first = 0;   // script of the first letter
    uint8_t  flags = 0;
    bool risky() const { return mask != 0 && !(flags & T_SKIP); }
};

inline uint32_t lead_byte_scripts(unsigned char b) {
    auto bit = [](int s) { return 1u << s; };
    if (b >= 0xC3 && b <= 0xC9) return bit(S_LATIN);
    if (b >= 0xCD && b <= 0xCF) return bit(S_GREEK);
    if (b >= 0xD0 && b <= 0xD4) return bit(S_CYRILLIC);
    if (b >= 0xD5 && b <= 0xD7) return bit(S_ARMENIAN) | bit(S_HEBREW);
    if (b >= 0xD8 && b <= 0xDB) return bit(S_ARABIC);
    if (b == 0xE0) return bit(S_DEVANAGARI) | bit(S_BENGALI) | bit(S_INDIC) | bit(S_THAI) | bit(S_SEA) | bit(S_TIBETAN) | bit(S_ARABIC);
    if (b == 0xE1) return bit(S_GEORGIAN) | bit(S_HANGUL) | bit(S_SEA) | bit(S_GREEK) | bit(S_LATIN) | bit(S_OTHER);
    if (b == 0xE3) return bit(S_KANA) | bit(S_HAN) | bit(S_HANGUL);
    if (b >= 0xE4 && b <= 0xE9) return bit(S_HAN);
    if (b >= 0xEA && b <= 0xED) return bit(S_HANGUL) | bit(S_OTHER);
    if (b == 0xEF) return bit(S_HAN) | bit(S_KANA) | bit(S_ARABIC) | bit(S_HEBREW) | bit(S_LATIN);
    return 0;   // 0xC2, 0xCA-0xCC, 0xE2 (punctuation, symbols), 0xF0+ (emoji and rare CJK): left alone
}

inline token_info classify(const std::string & piece, bool control) {
    token_info t;
    if (control) { t.flags = T_SKIP; return t; }
    bool seen_letter = false, lead_ws = false, lead_other = false, lead_open = false;
    size_t i = 0;
    while (i < piece.size()) {
        bool inc = false;
        const size_t at = i;
        const uint32_t c = utf8_next(piece, i, &inc);
        if (c == 0xFFFD) {
            t.flags |= T_PARTIAL;
            const unsigned char b = (unsigned char) piece[at];
            if (b >= 0xC0) t.mask |= lead_byte_scripts(b);
            continue;
        }
        if (c >= '0' && c <= '9') t.flags |= T_DIGIT;
        const script s = script_of(c);
        if (s != S_NONE) {
            t.mask |= 1u << s;
            if (!seen_letter) { seen_letter = true; t.first = s; }
        } else if (!seen_letter) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0xA0) lead_ws = true;
            else if (c == '(' || c == '[' || c == '{' || c == '"' || c == '\'' || c == '`' || c == '*' || c == '/' || c == 0xAB ||
                     c == 0x201C || c == 0x201E || c == 0x2018 || c == 0x300C || c == 0x300E || c == 0xFF08 || c == '<' || c == '#' ||
                     c == '@' || c == '=' ) lead_open = true;
            else if (c == '_') { /* "_word": treated like a glued start */ }
            else lead_other = true;
        }
    }
    if (lead_open) t.flags |= T_LEAD_OPEN;
    else if (lead_ws) t.flags |= T_LEAD_WS;
    else if (lead_other) t.flags |= T_LEAD_PUNCT;
    return t;
}

// ---- state of the text so far --------------------------------------------------------------------------------------------
struct state {
    bool    active        = false;  // a dominant script exists and we are outside a code block
    uint8_t dom           = 0;      // dominant script (family representative)
    bool    quoted        = false;  // inside brackets, quotes or inline code on the current line
    uint8_t last          = 0;      // script of the last character if it is a letter
    bool    line_start    = true;   // nothing but whitespace since the last newline
    bool    after_space   = false;  // the last character is whitespace
    bool    glued_punct   = false;  // the text ends with [native letter][. ? ! : ;]
    bool    prev_native   = false;  // the previous word is written in the dominant script (or ends with , or a dash)
    uint8_t prev_word     = 0;      // script of the last letter of the previous word
};

// State of prose text `t` (the caller has already established that it is not inside a code block).
inline state analyse_prose(const std::string & t) {
    state st;
    std::vector<uint32_t> cps;
    cps.reserve(t.size());
    bool incomplete = false;
    for (size_t i = 0; i < t.size();) cps.push_back(utf8_next(t, i, &incomplete));
    if (incomplete || cps.empty()) return st;   // in the middle of a multi-byte character: let it finish
    // dominant script over the last ~100 characters
    int cnt[S_COUNT] = {0};
    int letters = 0;
    for (size_t k = cps.size() > 100 ? cps.size() - 100 : 0; k < cps.size(); k++) {
        const uint8_t s = family(script_of(cps[k]));
        if (s) { cnt[s]++; letters++; }
    }
    int best = 0;
    for (int s = 1; s < S_COUNT; s++) if (cnt[s] > cnt[best]) best = s;
    if (best == 0 || cnt[best] < 8 || cnt[best] <= 2 * (letters - cnt[best])) return st;
    st.active = true;
    st.dom = (uint8_t) best;
    // brackets / quotes / inline code on the current line
    size_t ls = cps.size();
    while (ls > 0 && cps[ls - 1] != '\n') ls--;
    int paren = 0, guil = 0, tick = 0, dq = 0, cq = 0, cjk = 0;
    for (size_t k = ls; k < cps.size(); k++) {
        const uint32_t c = cps[k];
        if (c == '(' || c == 0xFF08) paren++; else if (c == ')' || c == 0xFF09) paren--;
        else if (c == 0xAB) guil++; else if (c == 0xBB) guil--;
        else if (c == 0x201C || c == 0x201E) cq++; else if (c == 0x201D) cq--;
        else if (c == 0x300C || c == 0x300E) cjk++; else if (c == 0x300D || c == 0x300F) cjk--;
        else if (c == '`') tick++; else if (c == '"') dq++;
    }
    st.quoted = paren > 0 || guil > 0 || cq > 0 || cjk > 0 || tick % 2 || dq % 2;
    const uint32_t last = cps.back();
    st.last = script_of(last);
    st.after_space = last == ' ' || last == '\t' || last == '\n' || last == 0xA0;
    size_t k = cps.size();
    while (k > ls && (cps[k - 1] == ' ' || cps[k - 1] == '\t')) k--;
    st.line_start = k == ls;
    if ((last == '.' || last == '?' || last == '!' || last == ':' || last == ';') && cps.size() >= 2)
        st.glued_punct = family(script_of(cps[cps.size() - 2])) == st.dom;
    // previous word (the one before the trailing spaces)
    if (k > ls) {
        const uint32_t pl = cps[k - 1];
        if (pl == ',' || pl == 0x2014 || pl == 0x2013 || pl == '-') st.prev_native = true;
        size_t j = k;
        while (j > ls && cps[j - 1] != ' ' && cps[j - 1] != '\t') {
            const uint8_t s = script_of(cps[j - 1]);
            if (s && !st.prev_word) st.prev_word = s;
            if (family(s) == st.dom) { st.prev_native = true; break; }
            j--;
        }
    }
    return st;
}

// State of a complete text: inactive inside an open ``` block.
inline state analyse(const std::string & t) {
    size_t fences = 0, pos = 0;
    while ((pos = t.find("```", pos)) != std::string::npos) { fences++; pos += 3; }
    return fences % 2 ? state() : analyse_prose(t);
}

// Incremental version for a sampler: keeps a bounded tail of the text and tracks ``` blocks across the whole stream,
// so trimming the tail cannot lose an open code block.
struct tracker {
    std::string text;
    bool in_fence = false;
    int  ticks    = 0;
    size_t skip   = 0;   // bytes still ignored at the start of a segment
    void clear() { text.clear(); in_fence = false; ticks = 0; skip = 0; }
    // A control token: new turn, end of reasoning, tool call. Chat templates put a role word right after the turn
    // token ("assistant\n", "model\n"); it must not count as text, or nine Latin letters would make Latin the dominant
    // script and gate the first word of a Russian answer. So the rest of that line, at most 24 bytes, is ignored.
    void boundary() { clear(); skip = 24; }
    void push(const std::string & piece) {
        for (const char ch : piece) {
            if (ch == '`') { if (++ticks == 3) in_fence = !in_fence; } else ticks = 0;
        }
        size_t start = 0;
        if (skip > 0) {
            const size_t nl = piece.find('\n');
            if (nl != std::string::npos && nl < skip) {
                start = nl + 1;
                skip = 0;
            } else if (piece.size() <= skip) {
                skip -= piece.size();
                return;
            } else {
                start = skip;
                while (start < piece.size() && ((unsigned char) piece[start] & 0xC0) == 0x80) start++;   // do not split a character
                skip = 0;
            }
        }
        text.append(piece, start, std::string::npos);
        if (text.size() > 1024) {
            size_t cut = text.size() - 512;
            while (cut < text.size() && ((unsigned char) text[cut] & 0xC0) == 0x80) cut++;   // do not split a character
            text.erase(0, cut);
        }
    }
    state get() const { return in_fence ? state() : analyse_prose(text); }
};

// ---- the rule ---------------------------------------------------------------------------------------------------------------
enum verdict : uint8_t { V_ALLOW = 0, V_SOFT = 1, V_FOREIGN = 2, V_HARD = 3 };

inline verdict judge(const token_info & t, const state & st) {
    if (!st.active || !t.risky() || (t.flags & T_DIGIT)) return V_ALLOW;
    const uint32_t dom_bits = st.dom == S_HAN ? ((1u << S_HAN) | (1u << S_KANA)) : (1u << st.dom);
    const uint32_t latin = 1u << S_LATIN;
    if (t.flags & T_PARTIAL) {
        // a piece of a multi-byte character: judge by what its lead byte can start
        if (t.mask == 0 || (t.mask & (dom_bits | latin))) return V_ALLOW;
        if (st.last && (t.mask & (1u << st.last))) return V_ALLOW;
        return st.quoted ? V_ALLOW : V_FOREIGN;
    }
    const uint32_t foreign = t.mask & ~dom_bits & ~latin;
    if (foreign) {
        // continuing a run of that script that is already open (a requested translation, a quoted word) is free
        const uint32_t run = !st.last ? 0u : (st.last == S_HAN || st.last == S_KANA) ? ((1u << S_HAN) | (1u << S_KANA)) : (1u << st.last);
        if (run && !(foreign & ~run)) return V_ALLOW;
        return st.quoted ? V_ALLOW : V_FOREIGN;
    }
    if (st.dom == S_LATIN) return V_ALLOW;
    // Latin inside text of a non-Latin script
    const bool strict = glue_is_error(st.dom);
    if (!(t.mask & latin)) {
        // a native piece glued to a Latin word ("light" + "ный")
        const bool bare_native = !(t.flags & (T_LEAD_WS | T_LEAD_OPEN | T_LEAD_PUNCT));
        return bare_native && strict && st.last == S_LATIN && family(t.first) == st.dom ? V_HARD : V_ALLOW;
    }
    if (t.mask & dom_bits) {
        // one piece with both scripts
        if (t.first == S_LATIN || strict) return strict ? V_HARD : V_SOFT;
    }
    const bool bare = !(t.flags & (T_LEAD_WS | T_LEAD_OPEN | T_LEAD_PUNCT));
    if (t.first == S_LATIN) {
        if (t.flags & T_LEAD_OPEN) return V_ALLOW;                         // "(word", "`code", "«name"
        if (bare) {
            if (st.last == S_LATIN) return V_ALLOW;                        // continues a Latin word
            if (family(st.last) == st.dom) return strict ? V_HARD : V_SOFT;   // glued to a native word
            if (st.glued_punct && !st.quoted) return strict ? V_HARD : V_SOFT;
            if (!st.after_space && !st.line_start) return V_ALLOW;         // after a digit, a hyphen, an opening bracket ...
        }
        // a new Latin word
        if (st.quoted || st.line_start) return V_ALLOW;
        return st.prev_native ? V_SOFT : V_ALLOW;
    }
    return V_ALLOW;
}

// ---- applying it to a logit vector ---------------------------------------------------------------------------------------------
struct params {
    float margin         = 2.5f;   // a Latin word after a native word passes when it beats every allowed token by this much
    float foreign_margin = 4.0f;   // the same for a switch to another non-Latin script
    float depth          = 8.0f;   // tokens more than this many logits below the best allowed token are left alone
    float slack          = 4.0f;   // one pass is enough while the best allowed token is within this of the top
};

// The verdict depends only on the state and on (mask, first, flags) of a token, and a vocabulary has few distinct
// triples. Tokens are therefore grouped into classes once per vocabulary; each step judges the classes, not the tokens.
struct vocab_classes {
    enum { MAX_CLASSES = 4096 };
    std::vector<uint16_t>   cls;    // class of every token
    std::vector<token_info> reps;   // one token_info per class; class 0 is "leave alone"
    const token_info & of(size_t id) const { return reps[cls[id]]; }
    size_t size() const { return cls.size(); }
};

inline vocab_classes make_classes(const std::vector<token_info> & info) {
    vocab_classes vc;
    vc.cls.resize(info.size());
    vc.reps.push_back(token_info());
    std::vector<std::pair<uint64_t, uint16_t>> seen;   // sorted by key
    for (size_t i = 0; i < info.size(); i++) {
        const token_info & t = info[i];
        const uint64_t key = ((uint64_t) t.mask << 16) | ((uint64_t) t.first << 8) | t.flags;
        if (key == 0) { vc.cls[i] = 0; continue; }
        auto it = std::lower_bound(seen.begin(), seen.end(), std::make_pair(key, (uint16_t) 0));
        if (it != seen.end() && it->first == key) { vc.cls[i] = it->second; continue; }
        if (vc.reps.size() >= vocab_classes::MAX_CLASSES) { vc.cls[i] = 0; continue; }   // never seen in practice
        const uint16_t c = (uint16_t) vc.reps.size();
        vc.reps.push_back(t);
        seen.insert(it, std::make_pair(key, c));
        vc.cls[i] = c;
    }
    return vc;
}

// `at(i)` returns a reference to the logit of entry i (i = 0 .. n-1) and `id_of(i)` its token id.
// Returns the number of removed tokens. `scratch` avoids allocations between calls.
// `path`, if given, receives 0 (nothing to do), 1 (one pass) or 2 (a second pass was needed).
//
// One pass over the logits collects every entry within depth + slack of the maximum. The maximum is not known in
// advance, so the pass starts from the maximum of every 16th entry, which is a lower bound and close enough to keep
// the candidate list short. The candidates are looked up in the class table; the best allowed one is found and the
// margins are applied down to `depth` below it. Tokens further down are never touched: no sampler picks them.
// A second pass is needed only when the best allowed token is more than `slack` below the top, that is, when the
// top candidates were slips or a confident switch.
template <class At, class Id>
inline int apply(At && at, Id && id_of, size_t n, const vocab_classes & vc, const state & st, const params & p,
                 std::vector<std::pair<float, int>> & scratch, int * path = nullptr) {
    if (path) *path = 0;
    if (!st.active || n == 0) return 0;
    const float NEG = -std::numeric_limits<float>::infinity();
    uint8_t vt[vocab_classes::MAX_CLASSES];
    const size_t n_cls = vc.reps.size();
    bool any = false;
    for (size_t c = 0; c < n_cls; c++) { vt[c] = (uint8_t) judge(vc.reps[c], st); any = any || vt[c] != V_ALLOW; }
    if (!any) return 0;
    auto verdict_at = [&](size_t i) { return vt[vc.cls[(size_t) id_of(i)]]; };
    auto keep = [&](uint8_t v, float l, float best_ok) {
        return v == V_ALLOW || (v == V_SOFT && l - best_ok > p.margin) || (v == V_FOREIGN && l - best_ok > p.foreign_margin);
    };

    const float width = p.depth + p.slack;
    float mx = NEG;
    for (size_t i = 0; i < n; i += 16) { const float l = at(i); if (l > mx) mx = l; }
    scratch.clear();
    for (size_t i = 0; i < n; i++) {
        const float l = at(i);
        if (l > mx - width) {
            if (l > mx) mx = l;
            scratch.emplace_back(l, (int) i);
        }
    }
    if (!(mx > NEG)) return 0;
    float best_ok = NEG;
    for (const auto & c : scratch) {
        if (c.first > best_ok && c.first > mx - width && verdict_at((size_t) c.second) == V_ALLOW) best_ok = c.first;
    }
    int removed = 0;
    if (best_ok >= mx - p.slack) {
        if (path) *path = 1;
        const float thr = best_ok - p.depth;
        for (const auto & c : scratch) {
            if (!(c.first > thr) || keep(verdict_at((size_t) c.second), c.first, best_ok)) continue;
            at((size_t) c.second) = NEG;
            removed++;
        }
        return removed;
    }
    if (path) *path = 2;
    if (!(best_ok > NEG)) {   // no allowed token near the top: find the best one anywhere
        for (size_t i = 0; i < n; i++) {
            const float l = at(i);
            if (l > best_ok && verdict_at(i) == V_ALLOW) best_ok = l;
        }
        if (!(best_ok > NEG)) return 0;   // nothing is allowed at all: do not empty the distribution
    }
    const float thr = best_ok - p.depth;
    for (size_t i = 0; i < n; i++) {
        const float l = at(i);
        if (!(l > thr) || keep(verdict_at(i), l, best_ok)) continue;
        at(i) = NEG;
        removed++;
    }
    return removed;
}

} // namespace script_guard
