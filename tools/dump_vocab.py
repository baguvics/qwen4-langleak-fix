"""Dump the token pieces of a GGUF to a flat binary file for sampler/test_script_guard.cpp. CPU only.

  python -X utf8 tools/dump_vocab.py            # -> data/vocab.bin

Format: uint32 n, then per token: uint8 type (GGUF token type), uint16 length, raw UTF-8 bytes.
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchlink  # noqa: E402,F401  (finds the langleak-bench checkout)
import lfcore  # noqa: E402

cfg = lfcore.load_local()
raws, types = lfcore.read_vocab(lfcore.gguf_reader(cfg))
out = os.path.join(lfcore.ROOT, "data", "vocab.bin")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "wb") as f:
    f.write(struct.pack("<I", len(raws)))
    for raw, ty in zip(raws, types):
        f.write(struct.pack("<BH", ty, len(raw)) + raw)
print(f"wrote {out}: {len(raws)} tokens")
