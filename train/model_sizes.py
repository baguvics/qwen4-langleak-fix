"""Estimate the memory of a 4-bit load from the safetensors headers alone (a few MB of range requests, no weights).

  python train/model_sizes.py                       # prints the biggest groups of tensors and the estimate
  python train/model_sizes.py --json sizes.json     # also saves every tensor's name, dtype and shape

bitsandbytes converts the weights of `nn.Linear` layers to 4 bits and leaves everything else in the stored
precision. A header shows names and shapes, not module types, so the rule here is: a 2-D tensor called `*.weight` is
a Linear layer unless its name matches --keep (embeddings, tables, norms, the output head). Tensors with three
dimensions (the stacked expert weights of this architecture) are plain parameters and stay as stored.
"""
import argparse
import json
import re
import struct
import urllib.request

HUB = "https://huggingface.co"


def get(url, start=None, end=None):
    req = urllib.request.Request(url, headers={"User-Agent": "model-sizes"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def header(repo, name, rev):
    url = f"{HUB}/{repo}/resolve/{rev}/{name}"
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    return json.loads(get(url, 8, 8 + n - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--json")
    ap.add_argument("--keep", default=r"embed|ngram|norm|lm_head",
                    help="regular expression: 2-D weights that are not Linear layers or that the 4-bit load skips")
    ap.add_argument("--off-gpu", default=r"ngram_embedding|^mtp[.]",
                    help="regular expression: tensors that are not on the GPU while training (Unsloth reads the n-gram "
                         "table from disk; transformers does not load the MTP head)")
    a = ap.parse_args()
    info = json.loads(get(f"{HUB}/api/models/{a.repo}/revision/{a.rev}"))
    shards = sorted(s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".safetensors"))
    width = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
    tensors = {}
    for s in shards:
        for name, t in header(a.repo, s, a.rev).items():
            if name != "__metadata__":
                tensors[name] = (t["dtype"], t["shape"])
    if a.json:
        with open(a.json, "w", encoding="utf8") as f:
            json.dump({k: dict(dtype=d, shape=s) for k, (d, s) in sorted(tensors.items())}, f, indent=0)
    groups = {}
    stored = loaded = on_gpu = 0
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        size = n * width[dtype]
        four_bit = len(shape) == 2 and name.endswith(".weight") and re.search(a.keep, name) is None
        after = n * 0.5 if four_bit else size
        stored += size
        loaded += after
        if re.search(a.off_gpu, name) is None:
            on_gpu += after
        key = re.sub(r"shard_[0-9]+", "shard_K", re.sub(r"[.][0-9]+[.]", ".N.", name))
        g = groups.setdefault(key, [0, 0, dtype, shape, four_bit])
        g[0] += 1
        g[1] += n
    gib = 2 ** 30
    print(f"{len(shards)} shards, {len(tensors)} tensors, {sum(g[1] for g in groups.values()) / 1e9:.2f} B parameters, "
          f"{stored / gib:.1f} GiB as stored")
    print(f"{'tensors':>7} {'params, M':>10} {'GiB stored':>10}  dtype  4-bit  example shape          name")
    for key, (count, n, dtype, shape, four_bit) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:24]:
        print(f"{count:7d} {n / 1e6:10.1f} {n * width[dtype] / gib:10.2f}  {dtype:5s}  {'yes' if four_bit else 'no ':3s}  "
              f"{str(shape):22s} {key}")
    print(f"after a 4-bit load: {loaded / gib:.1f} GiB in all, {on_gpu / gib:.1f} GiB of it on the GPU "
          f"(without the tensors matching --off-gpu), before activations")


if __name__ == "__main__":
    main()
