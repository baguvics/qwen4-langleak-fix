// ---- script guard (github: see sampler/README in the qwen4-langleak-fix repository) -------------------------------------------------
// llama.cpp glue for script_guard_core.h: one sampler at the head of the chain, enabled per request with
// "script_guard": true. Optional request fields: "script_guard_margin" (default 2.5), "script_guard_foreign_margin" (4.0).

#include "script_guard_core.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>

struct script_guard_ctx {
    const llama_vocab * vocab;
    script_guard::params p;
    script_guard::tracker text;
    std::shared_ptr<const script_guard::vocab_classes> vc;   // shared: the server clones the sampler at every step when drafting
    std::vector<std::pair<float, int>> scratch;
};

static const char * script_guard_name(const llama_sampler *) { return "script-guard"; }

static void script_guard_accept(llama_sampler * s, llama_token tok) {
    auto * c = (script_guard_ctx *) s->ctx;
    if (tok < 0 || (size_t) tok >= c->vc->size()) return;
    if (c->vc->of(tok).flags & script_guard::T_SKIP) { c->text.boundary(); return; }   // control token: new segment
    c->text.push(common_token_to_piece(c->vocab, tok, true));
}

// SCRIPT_GUARD_STATS=1 in the environment prints call counts and timings to stderr every 2000 calls.
static void script_guard_apply_impl(llama_sampler * s, llama_token_data_array * cur, int * path);
static void script_guard_apply(llama_sampler * s, llama_token_data_array * cur) {
    static const bool stats = std::getenv("SCRIPT_GUARD_STATS") != nullptr;
    if (!stats) { script_guard_apply_impl(s, cur, nullptr); return; }
    static std::atomic<long long> calls{0}, ns{0}, n_path[3], n_full{0};
    int path = 0;
    const auto t0 = std::chrono::steady_clock::now();
    script_guard_apply_impl(s, cur, &path);
    ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    n_path[path]++;
    if (cur->size == ((script_guard_ctx *) s->ctx)->vc->size()) n_full++;
    if (++calls % 2000 == 0) {
        std::fprintf(stderr, "script_guard stats: %lld calls, %.1f us avg, inactive %lld, fast %lld, slow %lld, full-vocab %lld\n",
                     calls.load(), ns.load() / 1000.0 / calls.load(), n_path[0].load(), n_path[1].load(), n_path[2].load(), n_full.load());
    }
}

static void script_guard_apply_impl(llama_sampler * s, llama_token_data_array * cur, int * path) {
    auto * c = (script_guard_ctx *) s->ctx;
    if (cur->size == 0) return;
    const script_guard::state st = c->text.get();
    if (!st.active) return;
    const size_t n_vocab = c->vc->size();
    int removed = 0;
    if (cur->size == n_vocab && cur->data[0].id == 0 && cur->data[cur->size - 1].id == (llama_token) cur->size - 1) {
        // the usual case at the head of the chain: the whole vocabulary in id order
        removed = script_guard::apply([&](size_t i) -> float & { return cur->data[i].logit; }, [](size_t i) { return i; },
                                      cur->size, *c->vc, st, c->p, c->scratch, path);
    } else {
        bool ok = true;
        for (size_t i = 0; i < cur->size && ok; i++) ok = cur->data[i].id >= 0 && (size_t) cur->data[i].id < n_vocab;
        if (ok) {
            removed = script_guard::apply([&](size_t i) -> float & { return cur->data[i].logit; },
                                          [&](size_t i) { return (size_t) cur->data[i].id; }, cur->size, *c->vc, st, c->p, c->scratch, path);
        }
    }
    if (removed) cur->sorted = false;
}

static void script_guard_reset(llama_sampler * s) { ((script_guard_ctx *) s->ctx)->text.clear(); }
static llama_sampler * script_guard_clone(const llama_sampler * s);
static void script_guard_free(llama_sampler * s) { delete (script_guard_ctx *) s->ctx; }
static llama_sampler_i script_guard_iface = { script_guard_name, script_guard_accept, script_guard_apply, script_guard_reset, script_guard_clone, script_guard_free };
static llama_sampler * script_guard_clone(const llama_sampler * s) {
    const auto * c = (const script_guard_ctx *) s->ctx;
    return llama_sampler_init(&script_guard_iface, new script_guard_ctx{ c->vocab, c->p, c->text, c->vc, {} });
}

static llama_sampler * script_guard_init(const llama_vocab * vocab, float margin, float foreign_margin) {
    // token classes are computed once per vocabulary
    static std::mutex mtx;
    static const llama_vocab * cached_vocab = nullptr;
    static std::shared_ptr<const script_guard::vocab_classes> cached;
    auto * c = new script_guard_ctx{ vocab, {}, {}, nullptr, {} };
    c->p.margin = margin;
    c->p.foreign_margin = foreign_margin;
    {
        std::lock_guard<std::mutex> lock(mtx);
        if (cached_vocab != vocab || !cached) {
            const int n = llama_vocab_n_tokens(vocab);
            std::vector<script_guard::token_info> info(n);
            for (int i = 0; i < n; i++) {
                const bool control = llama_vocab_is_control(vocab, i) || llama_vocab_is_eog(vocab, i);
                info[i] = script_guard::classify(control ? std::string() : common_token_to_piece(vocab, i, true), control);
            }
            cached = std::make_shared<const script_guard::vocab_classes>(script_guard::make_classes(info));
            cached_vocab = vocab;
        }
        c->vc = cached;
    }
    return llama_sampler_init(&script_guard_iface, c);
}
// ---- end script guard -----------------------------------------------------------------------------------------------------
