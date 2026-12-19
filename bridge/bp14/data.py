from __future__ import annotations

import argparse
import hashlib
import json
import random
import re

from . import sources as S
from .config import LENGTH_N, LENGTH_TOKENIZER, LENGTHS, MAIN_N, QUALITY_N, SEED, SOURCE_TASKS, workload_path
from .utils import get_logger, write_jsonl

log = get_logger("data")
LENGTH_CLAUSES = ["Governing Law", "Anti-Assignment", "Cap On Liability"]
YES_NO = {"yes": "Yes: the excerpt contains such a clause.", "no": "No: the excerpt does not contain such a clause."}


def task_records(task: str, rows, labels) -> list[dict]:
    prefix, instr = S.TASK_TEXT[task]
    crit = S.criteria_for(task, labels)
    return [{"id": f"{task}-{i:05d}", "task": task, "condition": "quality", "qtype": "choice", "text": t,
             "state": prefix + t, "gold": y, "instructions": instr, "options": list(labels),
             "criteria": {l: crit[l] for l in labels}, "meta": {"source": task}} for i, (t, y) in enumerate(rows)]


def quality(per_task: int, cfpb_shards: int) -> list[dict]:
    srcs = {"banking77": S.src_banking77, "bitext": S.src_bitext, "tw_sentiment": S.src_tw_sentiment,
            "tw_topic": S.src_tw_topic, "cfpb": lambda: S.src_cfpb(cfpb_shards)}
    by = {}
    for task in SOURCE_TASKS:
        tr, te, labels = srcs[task]()
        by[task] = task_records(task, S.take(te if te is not None else tr, per_task, f"{SEED}-{task}"), labels)
    out = []
    for k in range(per_task):
        out += [by[t][k] for t in SOURCE_TASKS if k < len(by[t])]
    return out


def length_windows(n: int, lengths: dict) -> dict[str, list[dict]]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LENGTH_TOKENIZER)
    docs = json.load(open(hf_hub_download("theatticusproject/cuad", "CUAD_v1/CUAD_v1.json", repo_type="dataset")))["data"]
    rng = random.Random(f"{SEED}-lengths")
    rng.shuffle(docs)
    out = {name: [] for name in lengths}
    for name, L in lengths.items():
        for d in docs:
            if len(out[name]) >= n:
                break
            para = d["paragraphs"][0]
            ctx = para["context"]
            enc = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc["input_ids"]) < L + 10:
                continue
            start = rng.randint(0, len(enc["input_ids"]) - L)
            a, b = enc["offset_mapping"][start][0], enc["offset_mapping"][start + L - 1][1]
            clause = LENGTH_CLAUSES[len(out[name]) % len(LENGTH_CLAUSES)]
            qa = next(q for q in para["qas"] if q["id"].endswith("__" + clause))
            spans = [(x["answer_start"], x["answer_start"] + len(x["text"])) for x in qa["answers"]]
            gold = "yes" if any(s < b and a < e for s, e in spans) else "no"
            details = re.sub(r"\s+", " ", qa["question"].split("Details:", 1)[-1]).strip()
            text = tok.decode(enc["input_ids"][start:start + L])
            out[name].append({"id": f"{name}-{len(out[name]):04d}", "task": "cuad", "condition": name, "qtype": "choice",
                              "text": text, "state": "Excerpt from a commercial contract:\n" + text, "gold": gold,
                              "instructions": f'Does this excerpt contain a clause of the type "{clause}"? Definition: {details}',
                              "options": ["yes", "no"], "criteria": dict(YES_NO),
                              "meta": {"tokens": L, "clause": clause, "contract": d["title"]}})
        log.info("%s: %d windows of %d tokens", name, len(out[name]), L)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="requests per task / per length (preflight)")
    ap.add_argument("--cfpb-shards", type=int, default=2)
    args = ap.parse_args()
    per_task = args.limit or QUALITY_N // len(SOURCE_TASKS)
    q = quality(per_task, args.cfpb_shards)
    sets = {"quality": q, "main": q[: (args.limit * 2 if args.limit else MAIN_N)]}
    sets.update(length_windows(args.limit or LENGTH_N, {k: v for k, v in LENGTHS.items()
                                                       if not args.limit or v <= 1024}))
    manifest = {}
    for name, recs in sets.items():
        for r in recs:
            r["condition"] = name
        write_jsonl(workload_path(name), recs)
        manifest[name] = {"n": len(recs), "sha256": hashlib.sha256(workload_path(name).read_bytes()).hexdigest()}
        log.info("%s: %d requests", name, len(recs))
    (workload_path("manifest").with_suffix(".json")).write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
