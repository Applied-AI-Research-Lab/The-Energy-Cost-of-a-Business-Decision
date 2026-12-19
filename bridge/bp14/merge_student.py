from __future__ import annotations

import argparse
import json
import shutil
import sys

from .config import DEFAULT_ADAPTERS, MERGED_STUDENT_DIR, SYSTEMS
from .utils import get_logger

log = get_logger("merge")
MIN_FREE_GB = 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check paths and disk space")
    args = ap.parse_args()
    base = SYSTEMS["student_gemmaE2b"]["model"]
    adapter = DEFAULT_ADAPTERS["BP14_ADAPTER_GEMMAE2B"]
    out = MERGED_STUDENT_DIR
    done = out / "MERGED_OK.json"
    if done.exists():
        log.info("merged model already present: %s", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free / 1e9
    log.info("base %s | adapter %s | out %s | free disk %.0f GB", base, adapter, out, free)
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.0f} GB free on the disk of {out.parent} (need >= {MIN_FREE_GB} GB)")
    import os
    if not os.path.isdir(adapter):
        sys.exit(f"STOP: adapter not found: {adapter}")
    if args.check:
        log.info("check OK"); return
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, AutoTokenizer

    from .student import load_model
    tok, model = load_model(base, "cpu", torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    try:
        AutoProcessor.from_pretrained(base).save_pretrained(out)
    except Exception as e:
        log.warning("processor not saved: %s", repr(e)[:200])
    try:
        from huggingface_hub import snapshot_download
        src = snapshot_download(base, allow_patterns=["*.json", "*.jinja", "tokenizer*"])
        for f in os.listdir(src):
            if (f.endswith(".jinja") or f in ("generation_config.json", "chat_template.json")) and not (out / f).exists():
                shutil.copy(os.path.join(src, f), out / f)
    except Exception as e:
        log.warning("extra config files not copied: %s", repr(e)[:200])
    done.write_text(json.dumps({"base": base, "adapter": adapter, "dtype": "bfloat16"}, indent=1))
    log.info("merged model saved: %s", out)


if __name__ == "__main__":
    main()
