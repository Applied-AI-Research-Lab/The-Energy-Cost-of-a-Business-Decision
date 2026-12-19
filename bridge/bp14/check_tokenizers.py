from __future__ import annotations

from .config import HF_MODELS, STUDENTS
from .prompts import READOUT_PREFILL
from .readout import char_token_ids


def main():
    from transformers import AutoTokenizer

    ok = True
    for key in ("qwen", "gemma", *STUDENTS):
        repo = HF_MODELS.get(key) or STUDENTS[key]
        try:
            tok = AutoTokenizer.from_pretrained(repo)
        except Exception as e:
            print(f"[skip] {repo}: tokenizer not accessible here ({type(e).__name__}); checked on the server")
            continue
        try:
            ids = char_token_ids(tok)
            text = tok.apply_chat_template([{"role": "user", "content": "Q"}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            tail = (text + READOUT_PREFILL)[-80:].replace("\n", "\\n")
            print(f"[ok]   {repo}: digit/']' ids {list(ids.values())[:4]}... | prompt tail: ...{tail}")
        except Exception as e:
            ok = False
            print(f"[FAIL] {repo}: {e}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
