"""Preference training of a small LoRA against language slips. Runs on a rented GPU, not on the test machine.

  python train_orpo.py check --pairs pairs.jsonl --out run      # seconds: tokenizer and data only, no model, no GPU
  python train_orpo.py smoke --pairs pairs.jsonl --out run      # minutes: every check that can fail, no training
  python train_orpo.py train --pairs pairs.jsonl --out run      # the checks again, then training and export
  python train_orpo.py export --out run                         # only if the export at the end of `train` failed

Recipe (the German ORPO follow-up in QwenLM/Qwen4#15, extended to many languages):
  * base model at 4 bits, LoRA r=16 on the attention and Gated DeltaNet projections, experts and n-gram table frozen;
  * loss = NLL of the corrected answer + beta * ORPO odds-ratio term, the latter only on the tokens where the
    corrected and the original answer differ (every differing stretch, not the identical text between two of them);
  * the adapter is saved as PEFT safetensors (always) and exported to a GGUF LoRA for llama.cpp `--lora`.

`smoke` exists because GPU time is paid: it loads the model, prints what LoRA would train, checks the tokenisation
against the prompt llama.cpp renders, runs one forward and backward pass on the longest pair and exports the still
untrained adapter, so that the export and `--lora` loading can be tested while the real training runs.

Not verified before the first rented run (the checks above are there to find out): memory use of the 4-bit load,
which modules Unsloth's "attention" switch selects for this architecture, training speed.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs_lib import build_example, split_holdout  # noqa: E402

REFERENCE_PARAMS = 16.3e6   # trainable parameters reported for r=16 in the reference recipe
# The attention and Gated DeltaNet projections of the language model: 16.25 M parameters at r=16 by their shapes.
# Unsloth's automatic choice (2026.12.3) also adds the expert weights and the hyper-connections, 955 M in all.
REFERENCE_TARGETS = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj"


def log(out, **row):
    row["t"] = round(time.time(), 1)
    with open(os.path.join(out, "log.jsonl"), "a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def memory():
    import torch
    m = {}
    if torch.cuda.is_available():
        m["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        m["vram_reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 2)
    try:
        import psutil
        m["ram_rss_gib"] = round(psutil.Process().memory_info().rss / 2**30, 2)
        m["ram_free_gib"] = round(psutil.virtual_memory().available / 2**30, 2)
    except ImportError:
        pass
    return m


def environment(out):
    import shutil
    import torch
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("unsloth", "transformers", "peft", "bitsandbytes", "tiktoken"):
        try:
            info[name] = __import__(name).__version__
        except Exception as e:  # noqa: BLE001
            info[name] = f"missing ({type(e).__name__})"
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = f"{p.name}, {p.total_memory / 2**30:.0f} GiB"
    info["disk_free_gib"] = round(shutil.disk_usage(out).free / 2**30, 1)
    info["hf_home"] = os.environ.get("HF_HOME", "(not set: ~/.cache/huggingface)")
    log(out, event="environment", **info, **memory())


# ---- data ------------------------------------------------------------------------------------------------------------

def encode_pairs(tok, rows, max_len, out, check_file=None):
    """Tokenise the way the model sees a request at inference: chat template with thinking off, then the answer."""
    eos = tok.eos_id if getattr(tok, "eos_id", None) is not None else tok.eos_token_id
    plain = (lambda s: tok.tokenize_segment(s, allow_special=False)) if hasattr(tok, "tokenize_segment") \
        else (lambda s: tok.encode(s, add_special_tokens=False))

    def prompt_ids(text, **how):
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                      return_dict=True, **(how or thinking_off))
        ids = enc["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return ids[0] if ids and isinstance(ids[0], list) else ids

    # "thinking off" has two spellings in this template; use the one that renders the prompt exactly as llama.cpp does
    thinking_off = dict(enable_thinking=False)
    if check_file and os.path.exists(check_file):
        chk = json.load(open(check_file, encoding="utf8"))
        tried = {}
        for how in (dict(enable_thinking=False), dict(reasoning_effort="off"),
                    dict(enable_thinking=False, reasoning_effort="off")):
            try:
                tried[json.dumps(how)] = tok.decode(prompt_ids(chk["user"], **how))
            except Exception as e:  # noqa: BLE001
                tried[json.dumps(how)] = f"failed: {type(e).__name__}: {e}"
        match = [k for k, v in tried.items() if v == chk["prompt"]]
        log(out, event="template_check", same_as_llama_cpp=bool(match), using=match[:1], llama_cpp=chk["prompt"][-200:],
            rendered={k: v[:60] + " ... " + v[-120:] for k, v in tried.items()})
        if not match:
            sys.exit("the chat template renders differently from llama.cpp: training would not match inference")
        thinking_off = json.loads(match[0])

    examples, dropped = [], {}
    for r in rows:
        ex, why = build_example(prompt_ids(r["prompt"]), plain(r["chosen"]), plain(r["rejected"]), eos, max_len)
        if ex is None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        ex.update(lang=r["lang"], n=r["n"], seed=r.get("seed", 0))
        examples.append(ex)
    lens = sorted(len(e["chosen"]) for e in examples) or [0]
    spans = sorted(sum(e - s for s, e in ex["hunks_c"]) for ex in examples) or [0]
    hunks = sorted(len(ex["hunks_c"]) for ex in examples) or [0]
    log(out, event="data", pairs=len(rows), usable=len(examples), dropped=dropped, eos_id=eos,
        tokens_median=lens[len(lens) // 2], tokens_max=lens[-1], stretches_median=hunks[len(hunks) // 2],
        stretches_max=hunks[-1], differing_tokens_median=spans[len(spans) // 2], differing_tokens_max=spans[-1])
    if examples:
        e = examples[0]
        tail = "".join(tok.decode([t]) for t in e["chosen"][max(0, e["answer_start"] - 12):e["answer_start"] + 8])
        log(out, event="prompt_tail", text=tail, note="the prompt must end exactly where the answer starts")
    return examples


# ---- model -----------------------------------------------------------------------------------------------------------

def tokenizer(a):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)


def load(a, out, adapter=None):
    from unsloth import FastModel
    t0 = time.time()
    model, _ = FastModel.from_pretrained(model_name=adapter or a.model, max_seq_length=a.max_len, load_in_4bit=True,
                                         full_finetuning=False, trust_remote_code=True)
    log(out, event="loaded", seconds=round(time.time() - t0), **memory())
    big = sorted(((p.numel(), n, str(p.dtype), str(p.device)) for n, p in model.named_parameters()), reverse=True)[:6]
    log(out, event="largest_tensors", tensors=[dict(name=n, millions=round(c / 1e6), dtype=d, device=v) for c, n, d, v in big])
    if adapter:
        return model
    if a.targets:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, bias="none",
                                                 target_modules=a.targets, task_type="CAUSAL_LM"))
        model.gradient_checkpointing_enable()
    else:
        model = FastModel.get_peft_model(model, target_modules=a.target_names.split(","),
                                         finetune_vision_layers=False, finetune_language_layers=True,
                                         finetune_attention_modules=True, finetune_mlp_modules=False, r=a.rank,
                                         lora_alpha=a.rank, lora_dropout=0, bias="none",
                                         use_gradient_checkpointing="unsloth", random_state=a.seed)
    import re
    # the vision tower and the MTP draft head stay as they are: an untrained LoRA there is a no-op in the saved adapter
    frozen = 0
    for n, p in model.named_parameters():
        if p.requires_grad and re.search(r"visual|vision|(^|\.)mtp(\.|_)", n):
            p.requires_grad_(False)
            frozen += p.numel()
    if frozen:
        log(out, event="frozen_extra", millions=round(frozen / 1e6, 2), note="LoRA tensors on the vision tower or the MTP head")
    kinds, total = {}, 0
    for n, p in model.named_parameters():
        if p.requires_grad:
            total += p.numel()
            key = re.sub(r"\.\d+\.", ".N.", n.replace(".lora_A.default.weight", "").replace(".lora_B.default.weight", ""))
            k = kinds.setdefault(key, [0, 0])
            k[0] += 1
            k[1] += p.numel()
    log(out, event="lora_targets", trainable_millions=round(total / 1e6, 2), reference_millions=REFERENCE_PARAMS / 1e6,
        modules={k: dict(tensors=v[0], millions=round(v[1] / 1e6, 2)) for k, v in sorted(kinds.items())})
    bad = [k for k in kinds if "expert" in k or "ngram" in k or "embed" in k]
    if bad:
        sys.exit(f"LoRA would train modules that must stay frozen: {bad[:5]}; pass --targets with a narrower pattern")
    if a.rank == 16 and abs(total - REFERENCE_PARAMS) > 0.15 * REFERENCE_PARAMS and not a.allow_param_mismatch:
        msg = (f"{total / 1e6:.1f}M trainable parameters, the reference recipe has 16.3M: the targets differ. "
               f"Check the list above, then pass --targets or --allow-param-mismatch")
        if a.stage != "smoke":
            sys.exit(msg)
        log(out, event="param_mismatch", note=msg + " (smoke goes on; train would stop here)")
    return model


def scores(model, ex, grad):
    """Return (nll of the chosen answer, mean log-prob of the differing chosen tokens, of the rejected ones, first win).

    Both means run over every differing stretch of the pair. `first win` compares the two candidate tokens at the
    first differing position, where both sequences still share the same context; None when they are the same token.
    """
    import torch
    dev = model.get_input_embeddings().weight.device

    def logp(ids, positions):   # log-probabilities of the tokens at the given positions, each given what precedes it
        x = torch.tensor([ids], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0]
        idx = torch.tensor(positions, device=logits.device)
        rows = logits[idx - 1].float()
        # the token's logit minus the normaliser: the same as log_softmax without a second vocabulary-sized buffer
        return rows[0], rows.gather(1, x[0].to(rows.device)[idx, None])[:, 0] - torch.logsumexp(rows, dim=-1)

    with torch.set_grad_enabled(grad):
        c, r, a0 = ex["chosen"], ex["rejected"], ex["answer_start"]
        _, tok_c = logp(c, list(range(a0, len(c))))
        nll = -tok_c.mean()
        span_c = torch.cat([tok_c[s - a0:e - a0] for s, e in ex["hunks_c"]]).mean()
        first_row, tok_r = logp(r, [p for s, e in ex["hunks_r"] for p in range(s, e)])
        span_r = tok_r.mean()
        s0 = ex["hunks_r"][0][0]          # the same position in both sequences: everything before it is identical
        first_win = bool(first_row[c[s0]] > first_row[r[s0]]) if c[s0] != r[s0] else None
    return nll, span_c, span_r, first_win


def first_token_report(model, tok, ex, out):
    import torch
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([ex["chosen"][:ex["answer_start"]]], device=dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lp = torch.log_softmax(model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].float(), dim=-1)
    top = torch.topk(lp, 3)
    first = ex["chosen"][ex["answer_start"]]
    log(out, event="first_answer_token", ours=tok.decode([first]), ours_logprob=round(float(lp[first]), 3),
        model_top3=[(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)])


def orpo_term(span_c, span_r):
    import torch
    import torch.nn.functional as F

    def log1mexp(x):
        return torch.log1p(-torch.exp(torch.clamp(x, max=-1e-6)))
    return -F.logsigmoid((span_c - span_r) - (log1mexp(span_c) - log1mexp(span_r)))


def evaluate(model, held, out, tag):
    model.eval()
    nll, win, first, n_first = 0.0, 0, 0, 0
    for ex in held:
        a, c, r, f = scores(model, ex, grad=False)
        nll += float(a)
        win += float(c) > float(r)
        if f is not None:
            first += f
            n_first += 1
    n = max(1, len(held))
    log(out, event="heldout", tag=tag, pairs=len(held), nll=round(nll / n, 4), span_win_rate=round(win / n, 3),
        first_token_win_rate=round(first / max(1, n_first), 3))
    model.train()


def export(model, tok, out, name):
    """PEFT safetensors first (cannot fail in an interesting way), then the GGUF LoRA."""
    d = os.path.join(out, name)
    model.save_pretrained(d)
    log(out, event="saved_adapter", dir=d, files={f: os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)})
    try:
        g = os.path.join(out, name + "-gguf")
        path = model.save_pretrained_gguf(g, tok, save_method="lora", quantization_method="f16")
        files = {f: os.path.getsize(os.path.join(g, f)) for f in os.listdir(g) if f.endswith(".gguf")}
        log(out, event="saved_gguf", path=str(path), files=files)
    except Exception as e:  # noqa: BLE001
        log(out, event="gguf_export_failed", error=f"{type(e).__name__}: {e}"[:2000],
            note="the PEFT adapter above is complete; the export can be repeated with the `export` stage or offline")


# ---- stages ----------------------------------------------------------------------------------------------------------

def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    environment(a.out)
    rows = [json.loads(line) for line in open(a.pairs, encoding="utf8") if line.strip()]
    return rows


def run(a):
    import torch
    rows = prepare(a)
    # everything that needs only the tokenizer comes first: it fails in seconds, before the big download and load
    tok = tokenizer(a)
    train_rows, held_rows = split_holdout(rows)
    train = encode_pairs(tok, train_rows, a.max_len, a.out, a.template_check)
    held = encode_pairs(tok, held_rows, a.max_len, a.out, a.template_check)[:a.heldout]
    if not train:
        sys.exit("no usable pairs")
    if a.stage == "check":
        log(a.out, event="check_passed")
        return
    if not a.allow_download:
        # a shell without HF_HOME would quietly download 106 GiB again, into the small container disk
        from huggingface_hub import snapshot_download
        try:
            snapshot_download(a.model, local_files_only=True, ignore_patterns=["tokenizer-compat/*"])
        except Exception as e:  # noqa: BLE001
            sys.exit(f"the model is not complete in the Hugging Face cache (HF_HOME={os.environ.get('HF_HOME')}): "
                     f"{type(e).__name__}. Run pod_setup.sh download with the same HF_HOME, or pass --allow-download")
    model = load(a, a.out)
    model.train()

    # the model's own text must be cheap to predict; a high value means the tokens or the template are wrong
    probe = [float(scores(model, ex, grad=False)[0]) for ex in train[:4]]
    log(a.out, event="sanity_nll", values=[round(v, 3) for v in probe], note="expected well below 2 nats per token")
    if min(probe) > a.sanity_nll:
        sys.exit("the corrected answers look unlike the model's own text: check tokenisation before training")
    for ex in train[:3]:   # the first answer token: a missing newline or space after the template would show here
        first_token_report(model, tok, ex, a.out)

    longest = max(train, key=lambda e: len(e["chosen"]))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    nll, sc, sr, _ = scores(model, longest, grad=True)
    (nll + a.beta * orpo_term(sc, sr)).backward()
    model.zero_grad(set_to_none=True)
    step_s = time.time() - t0
    steps = math.ceil(len(train) * a.epochs)
    log(a.out, event="smoke_step", tokens=len(longest["chosen"]), seconds=round(step_s, 1),
        estimated_hours_upper=round(step_s * steps / 3600, 2), **memory())

    def trainable():
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    if a.stage == "smoke":
        before = dict(trainable=trainable(), nll=round(float(nll), 4))
        export(model, tok, a.out, "adapter-untrained")
        # training goes on after the export of epoch 1: the export must leave the model as it was
        model.train()
        nll2, sc2, sr2, _ = scores(model, longest, grad=True)
        (nll2 + a.beta * orpo_term(sc2, sr2)).backward()
        grad = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.requires_grad and p.grad is not None)
        model.zero_grad(set_to_none=True)
        after = dict(trainable=trainable(), nll=round(float(nll2), 4))
        same = before["trainable"] == after["trainable"] and abs(before["nll"] - after["nll"]) < 0.02 and grad > 0
        log(a.out, event="after_export", before=before, after=after, gradient_sum=round(grad, 4), unchanged=same)
        if not same:
            sys.exit("the export changed the model (merged or frozen adapter?): training could not go on after epoch 1")
        evaluate(model, held[:8], a.out, "smoke")
        log(a.out, event="smoke_passed")
        return

    evaluate(model, held, a.out, "before")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(steps / a.accum)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else max(0.0, (total - i) / max(1, total - warm)))
    rng = random.Random(a.seed)
    t_start, seen, stop = time.time(), 0, False
    acc = dict(nll=0.0, pref=0.0, n=0)
    for epoch in range(a.epochs):
        order = train[:]
        rng.shuffle(order)
        for ex in order:
            nll, sc, sr, _ = scores(model, ex, grad=True)
            pref = orpo_term(sc, sr)
            ((nll + a.beta * pref) / a.accum).backward()
            acc["nll"] += float(nll)
            acc["pref"] += float(pref)
            acc["n"] += 1
            seen += 1
            if seen % a.accum == 0 or seen == steps:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if seen % (a.accum * 5) == 0:
                el = time.time() - t_start
                log(a.out, event="train", epoch=epoch, seen=seen, of=steps, nll=round(acc["nll"] / acc["n"], 4),
                    pref=round(acc["pref"] / acc["n"], 4), lr=sched.get_last_lr()[0], hours=round(el / 3600, 2),
                    hours_left=round(el / seen * (steps - seen) / 3600, 2), **memory())
                acc = dict(nll=0.0, pref=0.0, n=0)
            if time.time() - t_start > a.max_hours * 3600:
                log(a.out, event="stopped_by_time_limit", seen=seen, of=steps)
                stop = True
                break
        export(model, tok, a.out, f"adapter-epoch{epoch + 1}" if not stop else "adapter-partial")
        model.train()
        log(a.out, event="after_export", trainable=trainable(), expected=len(params) and sum(p.numel() for p in params))
        evaluate(model, held, a.out, f"after epoch {epoch + 1}")
        if stop:
            break
    log(a.out, event="done", hours=round((time.time() - t_start) / 3600, 2))


def export_only(a):
    os.makedirs(a.out, exist_ok=True)
    model = load(a, a.out, adapter=a.adapter)
    export(model, tokenizer(a), a.out, "adapter-reexport")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "smoke", "train", "export"])
    ap.add_argument("--pairs", help="pairs.jsonl from make_pairs.py: lang, n, prompt, chosen, rejected")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--adapter", help="export stage: directory of a saved PEFT adapter")
    ap.add_argument("--template-check", help="prompt_check.json written by make_pairs.py generate")
    ap.add_argument("--max-len", type=int, default=1536, help="longer pairs are dropped, not truncated")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--target-names", default=REFERENCE_TARGETS, help="module names that get a LoRA, comma separated")
    ap.add_argument("--targets", help="regular expression of module names, applied with plain PEFT instead of Unsloth")
    ap.add_argument("--allow-param-mismatch", action="store_true")
    ap.add_argument("--allow-download", action="store_true", help="let the model load download what the cache lacks")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--beta", type=float, default=0.1, help="weight of the odds-ratio term (the ORPO paper's default)")
    ap.add_argument("--heldout", type=int, default=48)
    ap.add_argument("--max-hours", type=float, default=3.0, help="stop and save when training has run this long")
    ap.add_argument("--sanity-nll", type=float, default=3.0,
                    help="stop before training if the corrected answers cost more nats per token than this")
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()
    if a.stage == "export":
        if not a.adapter:
            sys.exit("--adapter is required")
        return export_only(a)
    if not a.pairs:
        sys.exit("--pairs is required")
    run(a)


if __name__ == "__main__":
    main()
