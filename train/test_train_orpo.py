"""Dry run of train_orpo.py on the CPU with a toy model and a toy tokenizer: python train/test_train_orpo.py

Needs torch (a CPU build is enough). It does not test Unsloth, the real model or the GGUF export; it runs the data
path, the loss, the training loop, the held-out report and the time limit, so that a typo there is found before
GPU time is paid for.
"""
import json
import os
import sys
import tempfile
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_orpo as T  # noqa: E402

VOCAB = 300


class ToyTokenizer:
    eos_id = 257

    def tokenize_segment(self, text, allow_special=False):
        return list(text.encode("utf8"))

    def apply_chat_template(self, messages, **kw):
        assert kw.get("enable_thinking") is False and kw.get("add_generation_prompt")
        return {"input_ids": [258] + self.tokenize_segment(messages[0]["content"]) + [259]}

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf8", "replace")


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(VOCAB, 48)
        self.rnn = torch.nn.GRU(48, 48, batch_first=True)      # causal: position i sees tokens up to i
        self.head = torch.nn.Linear(48, VOCAB)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, attention_mask=None):
        return types.SimpleNamespace(logits=self.head(self.rnn(self.emb(input_ids))[0]))


def main():
    rows = []
    for i in range(40):
        good = f"Antwort Nummer {i}: das Wetter ist heute gut und der Himmel ist klar."
        bad = good.replace("Wetter", "weather").replace("klar", "clear" if i % 3 == 0 else "klar")
        rows.append(dict(lang="de", n=i, seed=0, prompt=f"Frage {i}", chosen=good, rejected=bad))
    exported = []
    T.tokenizer = lambda a: ToyTokenizer()
    T.load = lambda a, out, adapter=None: ToyModel()
    T.export = lambda model, tok, out, name: exported.append(name)
    with tempfile.TemporaryDirectory() as d:
        pairs = os.path.join(d, "pairs.jsonl")
        with open(pairs, "w", encoding="utf8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        out = os.path.join(d, "run")

        def stage(name, *extra):
            sys.argv = ["train_orpo.py", name, "--pairs", pairs, "--out", out, "--accum", "4", "--lr", "0.02",
                        "--epochs", "6", "--sanity-nll", "99", "--allow-download", *extra]
            T.main()
        stage("check")
        stage("smoke")
        assert exported == ["adapter-untrained"], exported
        stage("train")
        log = [json.loads(line) for line in open(os.path.join(out, "log.jsonl"), encoding="utf8")]
        held = [r for r in log if r["event"] == "heldout" and r["tag"] != "smoke"]
        data = [r for r in log if r["event"] == "data"][-2]
        assert data["usable"] == 24 and data["stretches_max"] >= 2, data
        assert exported[1:] == [f"adapter-epoch{i}" for i in range(1, 7)], exported
        assert held[0]["tag"] == "before" and len(held) == 7
        assert held[-1]["nll"] < held[0]["nll"], (held[0], held[-1])               # it learns the text
        assert held[-1]["span_win_rate"] >= max(0.9, held[0]["span_win_rate"]), (held[0], held[-1])
        assert held[-1]["first_token_win_rate"] >= 0.9, held[-1]                    # and prefers the corrected token
        stage("train", "--max-hours", "0")
        assert exported[-1] == "adapter-partial", exported
    print("train_orpo dry run: all checks passed")


if __name__ == "__main__":
    main()
