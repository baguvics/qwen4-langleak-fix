#!/usr/bin/env bash
# Prepare a rented Linux GPU machine for train_orpo.py. Run once, from the directory that holds this file.
#   bash pod_setup.sh            installs the libraries and checks that the model's architecture is known
#   bash pod_setup.sh download   also downloads the base model (about 106 GiB) into the Hugging Face cache
# Needs: an NVIDIA GPU (the first runs peaked at 36.4 GiB of VRAM), 64 GB of RAM, 200 GB of free disk. See README.
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf}"
export HF_XET_HIGH_PERFORMANCE=1
# Ubuntu 24.04 images mark the system Python as externally managed; this machine is a throwaway container
export PIP_BREAK_SYSTEM_PACKAGES=1
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h "$(dirname "$HF_HOME")" | tail -1
free -g | sed -n 2p

python -c "import torch; print('torch before install:', torch.__version__, 'cuda', torch.version.cuda)" || true
python -m pip install -q --upgrade pip
# gguf, protobuf, sentencepiece and mistral_common: Unsloth's GGUF export installs them itself when they are
# missing, and that inner pip call fails on an externally managed Python.
# Unsloth from the main branch: the LoRA GGUF export for this architecture needs unslothai/unsloth#21389,
# merged on 2026-12-04, after the last tagged release.
python -m pip install -q "unsloth @ git+https://github.com/unslothai/unsloth.git"     "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git" bitsandbytes peft accelerate     tiktoken xgrammar psutil gguf protobuf sentencepiece mistral_common
# unsloth_zoo may pull an older transformers; this architecture (qwen4_moe) needs 5.26 or newer
python -m pip install -q "transformers>=5.26"

python - "$MODEL" <<'EOF'
import importlib, sys
for name in ("torch", "transformers", "unsloth", "peft", "bitsandbytes"):
    try:
        print(f"{name:14s}", importlib.import_module(name).__version__)
    except Exception as e:
        print(f"{name:14s} FAILED: {type(e).__name__}: {e}")
        sys.exit(1)
import torch
print("torch after install:", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("the installed torch cannot use the GPU (the install may have replaced the image's build)")
    sys.exit(1)
# a 4-bit layer on the GPU: finds a broken bitsandbytes build in a second instead of after the model download
import bitsandbytes as bnb
layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
out = layer(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
print("bitsandbytes 4-bit layer on the GPU:", tuple(out.shape), out.dtype)
from transformers import AutoConfig
try:
    cfg = AutoConfig.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen4-35B-A3B", trust_remote_code=True)
    print("architecture known to this transformers build:", cfg.model_type)
except Exception as e:
    print("this transformers build does not know the model:", type(e).__name__, e)
    print("try: python -m pip install git+https://github.com/huggingface/transformers.git")
    sys.exit(1)
EOF

if [ "${1:-}" = "download" ]; then
    # snapshot_download and not the command-line tool: its name and options changed between hub versions
    time python - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], ignore_patterns=["tokenizer-compat/*"], max_workers=16)
print("model files in", path)
EOF
    du -sh "$HF_HOME"
fi
echo "setup finished"
