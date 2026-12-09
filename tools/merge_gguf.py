#!/usr/bin/env python3
"""Merge one or more llama.cpp LoRA adapters into a GGUF model, for runtimes that cannot load an adapter
(LM Studio, Ollama, Strata, ...).

    pip install gguf numpy
    python tools/merge_gguf.py --base Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
        --lora Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf \
        --out merged/Qwen4-35B-A3B-UD-IQ4_XS-langleak-00001-of-00002.gguf

The change to each weight is the one llama.cpp applies at run time with `--lora FILE:SCALE`:
    W' = W + SCALE * (alpha / rank) * B @ A,   rank = number of columns of B (llama.cpp: b->ne[0]).

Only the tensors an adapter touches are rewritten. Each is dequantized, the change is added in 32-bit floats,
and it is stored in F16 (default `--type f16`). The change of a small adapter is about the size of one rounding step
of an 8-bit quant, so storing it back in Q8_0 (`--type q8_0`) keeps only part of it: on Qwen4-35B-A3B UD-IQ4_XS
between 6% and 85% of the change per tensor survived in the tensors that were Q8_0. F16 keeps all of it and makes
the file larger (about 1.5 GB for the langleak-fix adapter). F32 and BF16 tensors stay in their type. Every other
tensor and every metadata key is copied byte for byte.

A model split into several files (`-00001-of-00002.gguf`): only the first file holds the touched tensors here, so
only it is rewritten. Name the output like the input (`...-00001-of-0000N.gguf`) and the other files are linked
(or, across drives, copied) next to it, which is where llama.cpp looks for them.

Check the result before you rely on it by its effect, not by token equality: run a leak test (for example
`uvx langleak-bench --base-url ... --tier ranked`) on the merged file and on the base model with `--lora`. Greedy
answers do not match token for token: storing the touched tensors in F16 alone changes the arithmetic (a merge at
scale 0 differs from the unchanged model as much).
"""
import argparse
import hashlib
import os
import re
import shutil
import sys

import numpy as np

try:
    import gguf
except ImportError:
    sys.exit("needs the gguf package: pip install gguf numpy")

WRITABLE = {"Q8_0", "F16", "BF16", "F32"}
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def field_value(reader, key):
    f = reader.fields.get(key)
    return None if f is None else f.contents()


def load_lora(spec):
    path, scale = spec, 1.0
    m = re.match(r"^(.*\.gguf):([0-9.]+)$", spec)
    if m:
        path, scale = m.group(1), float(m.group(2))
    r = gguf.GGUFReader(path)
    if field_value(r, "general.type") != "adapter" or field_value(r, "adapter.type") != "lora":
        sys.exit(f"{path}: not a llama.cpp LoRA adapter (general.type / adapter.type)")
    alpha = field_value(r, "adapter.lora.alpha") or 0.0
    pairs = {}
    for t in r.tensors:
        for end in (".lora_a", ".lora_b"):
            if t.name.endswith(end):
                pairs.setdefault(t.name[: -len(end)], {})[end] = t
    for name, ab in pairs.items():
        if set(ab) != {".lora_a", ".lora_b"}:
            sys.exit(f"{path}: {name} has only one of lora_a / lora_b")
    return {"path": path, "scale": scale, "alpha": float(alpha), "pairs": pairs, "arch": field_value(r, "general.architecture")}


def to_float(t):
    """Tensor values as float32, numpy shape (rows, cols) = (ne1, ne0)."""
    data = np.asarray(t.data)
    name = t.tensor_type.name
    if name == "F32":
        return data.astype(np.float32)
    if name == "F16":
        return data.astype(np.float32)
    return gguf.quants.dequantize(data, t.tensor_type).astype(np.float32)


def target_type(src, store):
    if src in ("F32", "BF16", "F16"):
        return src
    return "F16" if store == "f16" else (src if src in WRITABLE else "Q8_0")


def merged_tensor(base_t, loras, store):
    w = to_float(base_t)
    for lo in loras:
        ab = lo["pairs"].get(base_t.name)
        if ab is None:
            continue
        a = to_float(ab[".lora_a"])          # (rank, in)
        b = to_float(ab[".lora_b"])          # (out, rank)
        rank = b.shape[1]
        if a.shape[0] != rank or b.shape[0] != w.shape[0] or a.shape[1] != w.shape[1]:
            sys.exit(f"{base_t.name}: shapes do not fit (W {w.shape}, A {a.shape}, B {b.shape})")
        s = lo["scale"] * (lo["alpha"] / rank if lo["alpha"] else 1.0)
        w += s * (b @ a)
    src = base_t.tensor_type.name
    dst = target_type(src, store)
    qt = gguf.GGMLQuantizationType[dst]
    if dst == "F32":
        out = w.astype(np.float32)
    elif dst == "F16":
        out = w.astype(np.float16)
    else:
        out = gguf.quants.quantize(w, qt)
    return out, qt, src, dst


def main():
    ap = argparse.ArgumentParser(description="Merge llama.cpp LoRA adapters into a GGUF model.")
    ap.add_argument("--base", required=True, help="the model GGUF (the first file of a split model)")
    ap.add_argument("--lora", required=True, action="append",
                    help="an adapter GGUF, optionally FILE.gguf:SCALE (default scale 1.0); repeat or comma-separate")
    ap.add_argument("--out", required=True, help="output GGUF; for a split model name it ...-00001-of-0000N.gguf")
    ap.add_argument("--type", choices=["f16", "q8_0"], default="f16",
                    help="type of the rewritten tensors: f16 keeps the whole change (default); q8_0 is smaller and loses part of it")
    ap.add_argument("--dry-run", action="store_true", help="list what would change, write nothing")
    ap.add_argument("--copy-shards", action="store_true", help="copy the other files of a split model instead of linking")
    a = ap.parse_args()

    specs = [s for item in a.lora for s in item.split(",") if s]
    loras = [load_lora(s) for s in specs]
    base = gguf.GGUFReader(a.base)
    arch = field_value(base, "general.architecture")
    for lo in loras:
        if lo["arch"] and arch and lo["arch"] != arch:
            sys.exit(f"{lo['path']}: adapter is for '{lo['arch']}', the model is '{arch}'")

    names = {t.name for t in base.tensors}
    wanted = {n for lo in loras for n in lo["pairs"]}
    missing = sorted(wanted - names)
    split_count = int(field_value(base, "split.count") or 1)
    if missing:
        where = " (they may sit in another file of this split model, which this script does not rewrite)" if split_count > 1 else ""
        sys.exit(f"{len(missing)} adapter tensors are not in {a.base}{where}, e.g. {missing[:3]}")

    touched = [t for t in base.tensors if t.name in wanted]
    print(f"model: {a.base} ({arch}, {len(base.tensors)} tensors, file 1 of {split_count})")
    for lo in loras:
        print(f"adapter: {lo['path']} scale {lo['scale']} alpha {lo['alpha']} ({len(lo['pairs'])} tensors)")
    kinds = {}
    for t in touched:
        key = (t.tensor_type.name, target_type(t.tensor_type.name, a.type))
        kinds[key] = kinds.get(key, 0) + 1
    for (src, dst), n in sorted(kinds.items()):
        print(f"  {n} tensors {src} -> {dst}")
    if a.dry_run:
        return

    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    if split_count > 1:
        mb, mo = SPLIT_RE.search(a.base), SPLIT_RE.search(a.out)
        if not mb or not mo or mo.group(1) != "00001" or int(mo.group(2)) != split_count:
            sys.exit(f"split model: name --out like '<name>-00001-of-{split_count:05d}.gguf'")

    print("merging ...", flush=True)
    new = {}
    for i, t in enumerate(touched, 1):
        data, qt, src, dst = merged_tensor(t, loras, a.type)
        new[t.name] = (data, qt)
        if i % 20 == 0 or i == len(touched):
            print(f"  {i}/{len(touched)}", flush=True)

    w = gguf.GGUFWriter(a.out, arch, use_temp_file=False)
    for field in base.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=sub)
    note = "; ".join(f"{os.path.basename(lo['path'])} sha256:{sha256(lo['path'])} scale {lo['scale']}" for lo in loras) + f"; stored as {a.type}"
    w.add_key_value("general.merged_lora_adapters", note, gguf.GGUFValueType.STRING)
    for t in base.tensors:
        if t.name in new:
            data, qt = new[t.name]
            w.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, qt)
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in base.tensors:
        w.write_tensor_data(new[t.name][0] if t.name in new else t.data, tensor_endianess=base.endianess)
    w.close()
    print(f"wrote {a.out}")

    if split_count > 1:
        prefix_in = a.base[: SPLIT_RE.search(a.base).start()]
        prefix_out = a.out[: SPLIT_RE.search(a.out).start()]
        for n in range(2, split_count + 1):
            src = f"{prefix_in}-{n:05d}-of-{split_count:05d}.gguf"
            dst = f"{prefix_out}-{n:05d}-of-{split_count:05d}.gguf"
            if os.path.exists(dst):
                continue
            if not a.copy_shards:
                try:
                    os.link(src, dst)
                    print(f"linked {dst}")
                    continue
                except OSError:
                    pass
            shutil.copyfile(src, dst)
            print(f"copied {dst}")


if __name__ == "__main__":
    main()
