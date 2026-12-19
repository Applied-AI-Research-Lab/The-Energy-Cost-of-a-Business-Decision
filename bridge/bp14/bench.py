from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .config import (BATCH1_CAP, BATCHES, DEFAULT_ADAPTERS, GEN_MAX_TOKENS, IDLE_SECONDS, LENGTH_BATCH, LENGTHS,
                     READOUT_PRUNE, READOUT_TOP_LOGPROBS, REPS, SEED, SYSTEMS, THINK, VLLM_GPU_MEM, VLLM_MAX_MODEL_LEN,
                     results_dir, workload_path)
from .energy import EnergyMeter, MockNVML, idle_power
from .utils import append_jsonl, get_logger, read_jsonl

log = get_logger("bench")


class Mock:

    def __init__(self, nvml=None):
        self.nvml = nvml

    def decide(self, recs):
        if self.nvml is not None:
            self.nvml.busy = True
        time.sleep(0.01 + 0.002 * len(recs) * (1 + sum(len(r["state"]) for r in recs) / len(recs) / 2000))
        if self.nvml is not None:
            self.nvml.busy = False
        rng = np.random.default_rng(len(recs))
        out = []
        for r in recs:
            w = rng.random(len(r["options"]))
            w[r["options"].index(r["gold"])] += 1.0
            out.append(dict(zip(r["options"], (w / w.sum()).tolist())))
        return out


class Clef:
    def __init__(self, variant):
        from .runners import clef
        self.c = clef
        self.state = clef.load(variant)

    def decide(self, recs):
        model, processor, enc, col = self.state
        return self.c.predict_batch(model, processor, enc, col, recs)


class Pplx:
    def __init__(self):
        from .runners import pplx
        self.p = pplx
        self.model, self.answer = pplx.load()

    def decide(self, recs):
        from .prompts import pplx_row
        rows = [pplx_row(r) for r in recs]
        preds = self.model.predict(rows)
        return [self.p.to_probs(r, self.p._to_list(p), self.answer(row["question"], p))[0] for r, row, p in zip(recs, rows, preds)]


def vllm_engine(model: str, precision: str):
    from vllm import LLM
    kw = dict(model=model, max_model_len=VLLM_MAX_MODEL_LEN, gpu_memory_utilization=VLLM_GPU_MEM,
              enable_prefix_caching=True, max_logprobs=READOUT_TOP_LOGPROBS, seed=SEED, max_num_seqs=128)
    if precision == "fp8" and "FP8" not in model:
        kw["quantization"] = "fp8"
    try:
        return LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})
    except TypeError:
        return LLM(**kw)


class VllmReadout:

    def __init__(self, model, precision, truncate=False):
        from .readout import char_token_ids, vllm_backend
        self.truncate = truncate
        self.llm = vllm_engine(model, precision)
        self.tok = self.llm.get_tokenizer()
        self.cids = char_token_ids(self.tok)
        self.backend = vllm_backend(self.llm, READOUT_TOP_LOGPROBS)

    def decide(self, recs):
        from .prompts import READOUT_PREFILL, readout_user_prompt
        from .readout import score_options
        from .runners.vllm_llm import chat_ids
        if self.truncate:
            from .student import truncate_text
            recs_in = [truncate_text(r, self.tok) for r in recs]
        else:
            recs_in = recs
        pre = [chat_ids(self.tok, readout_user_prompt(r), READOUT_PREFILL) for r in recs_in]
        probs, _ = score_options(pre, [len(r["options"]) for r in recs], self.backend, self.cids, prune=READOUT_PRUNE)
        return [dict(zip(r["options"], p)) for r, p in zip(recs, probs)]


class VllmGen:
    def __init__(self, model, precision, think=False):
        self.llm = vllm_engine(model, precision)
        self.tok = self.llm.get_tokenizer()
        self.think = think
        self.tokens_out = []

    def decide(self, recs):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        from .prompts import generative_user_prompt, verbalized_probs
        from .runners.vllm_llm import chat_ids, final_answer_text, parse_generation
        if self.think:
            sp = SamplingParams(temperature=THINK["temperature"], top_p=THINK["top_p"], top_k=THINK["top_k"],
                                max_tokens=THINK["max_tokens"], seed=SEED)
        else:
            sp = SamplingParams(temperature=0.0, max_tokens=GEN_MAX_TOKENS, seed=SEED)
        prompts = [TokensPrompt(prompt_token_ids=chat_ids(self.tok, generative_user_prompt(r), thinking=self.think))
                   for r in recs]
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        res = []
        for r, o in zip(recs, outs):
            self.tokens_out.append(len(o.outputs[0].token_ids))
            ans, conf = parse_generation(final_answer_text(o.outputs[0].text))
            res.append(verbalized_probs(ans, conf, r["options"]))
        return res


class Student:

    def __init__(self, model, adapter_env, truncate=True, cached_chunk=64):
        import torch

        from .readout import char_token_ids
        from .student import load_model, make_scorer
        self.truncate = truncate
        self.tok, self.model = load_model(model, "cuda", torch.bfloat16)
        path = (os.environ.get(adapter_env) or DEFAULT_ADAPTERS.get(adapter_env)) if adapter_env else None
        self.adapter = None
        if adapter_env is None:
            log.info("%s: base model without adapter (bridge readout)", model)
        elif path and os.path.isdir(path):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, path).merge_and_unload()
            self.adapter = path
        else:
            log.warning("no adapter found for %s; measuring the base backbone (energy is identical)", adapter_env)
        self.model.eval()
        self.cids = char_token_ids(self.tok)
        self.scorer = make_scorer(self.model, self.tok, self.cids, "cuda", bs=128,
                                  cached_chunk=cached_chunk)

    def decide(self, recs):
        from .student import prompt_ids, truncate_text
        pre = [prompt_ids(self.tok, truncate_text(r, self.tok) if self.truncate else r) for r in recs]
        probs, _ = self.scorer(pre, [len(r["options"]) for r in recs])
        return [dict(zip(r["options"], p)) for r, p in zip(recs, probs)]


def build(system: str, nvml=None):
    s = SYSTEMS[system]
    k = s["kind"]
    if k == "mock":
        return Mock(nvml)
    if k == "clef":
        return Clef("clef" if s["model"] == "Cloudflare/clef" else "clef_flash")
    if k == "pplx":
        return Pplx()
    if k == "vllm_readout":
        return VllmReadout(s["model"], s["precision"], truncate=s.get("truncate", False))
    if k == "hf_readout":
        return Student(s["model"], None, truncate=s.get("truncate", False), cached_chunk=s.get("cached_chunk", 64))
    if k in ("vllm_gen", "vllm_think"):
        return VllmGen(s["model"], s["precision"], think=k == "vllm_think")
    if k == "student":
        return Student(s["model"], s["adapter_env"])
    raise ValueError(k)


def plan(system: str, limit=None) -> list[dict]:
    s = SYSTEMS[system]
    cap = s.get("cap")
    out = []
    for b in s.get("batches", BATCHES):
        n = BATCH1_CAP if b == 1 else None
        n = min(x for x in (n, cap, limit) if x) if any((n, cap, limit)) else None
        out.append({"workload": "main", "batch": b, "n": n})
    if s.get("lengths", True):
        for name in LENGTHS:
            n = min(x for x in (cap, limit) if x) if any((cap, limit)) else None
            out.append({"workload": name, "batch": LENGTH_BATCH, "n": n})
    return out


def own_pids() -> set[int]:
    import os
    if not os.path.isdir("/proc"):
        return {os.getpid()}
    children = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(d))
    own, todo = set(), [os.getpid()]
    while todo:
        p = todo.pop()
        if p not in own:
            own.add(p)
            todo += children.get(p, [])
    return own


def other_gpu_processes(info: dict) -> int:
    pids = info.get("pids")
    if pids is None:
        return info["processes"]
    own = own_pids()
    return sum(1 for p in pids if p not in own)


def chunks(xs, b):
    return [xs[i:i + b] for i in range(0, len(xs), b)]


def reset_caches(sysobj):
    llm = getattr(sysobj, "llm", None)
    if llm is not None and hasattr(llm, "reset_prefix_cache"):
        llm.reset_prefix_cache()


def request_size(rec: dict) -> int:
    from .prompts import clef_record
    return len(json.dumps(clef_record(rec)))


def order_requests(recs, order: str):
    if order == "natural":
        return recs
    return sorted(recs, key=lambda r: (request_size(r), r["id"]))


def run_config(sysobj, meter, recs, batch, max_chunk=None, keep=None):
    reset_caches(sysobj)
    lat = []
    with meter.measure() as m:
        for ch in chunks(recs, batch):
            t0 = time.perf_counter()
            for sub in (chunks(ch, max_chunk) if max_chunk else [ch]):
                out = sysobj.decide(sub)
                if keep is not None:
                    keep += [(r, p) for r, p in zip(sub, out)]
            lat.append(time.perf_counter() - t0)
    return m.result, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=list(SYSTEMS), required=True)
    ap.add_argument("--gpu", type=int, required=True, help="physical GPU index (NVML)")
    ap.add_argument("--idle", action="store_true", help="measure idle power first (no model loaded)")
    ap.add_argument("--idle-seconds", type=float, default=IDLE_SECONDS)
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--limit", type=int, default=None, help="requests per configuration (pilot / preflight)")
    ap.add_argument("--mock-nvml", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--configs", default=None,
                    help="run only these configurations, e.g. 'main:8,main:1,len4k:32' (split a slow system over GPUs; "
                         "every configuration keeps all its repetitions on one GPU; the row records the GPU)")
    ap.add_argument("--order", choices=("natural", "length"), default="natural",
                    help="length: sort each workload by request size before batching (length bucketing); stores the "
                         "rep-0 predictions so the bucketed outputs can be compared with the natural-order quality run")
    args = ap.parse_args()
    nvml = MockNVML() if args.mock_nvml else None
    meter = EnergyMeter(args.gpu, backend=nvml)
    rd = results_dir(args.run_name)
    for sub in ("energy", "quality", "idle"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    if args.idle:
        log.info("GPU %d: measuring idle power for %.0f s", args.gpu, args.idle_seconds)
        r = idle_power(meter, args.idle_seconds)
        (rd / "idle" / f"gpu{args.gpu}.json").write_text(json.dumps({**r, "gpu": args.gpu, **meter.info()}, indent=1))
        log.info("GPU %d idle %.1f W", args.gpu, r["idle_w"])
    t0 = time.perf_counter()
    sysobj = build(args.system, nvml)
    load_s = time.perf_counter() - t0
    out = rd / "energy" / f"{args.system}.jsonl"
    done = {(r["workload"], r["batch"], r["rep"]) for r in read_jsonl(out)} if out.exists() else set()
    only = {(w, int(b)) for w, b in (c.split(":") for c in args.configs.split(","))} if args.configs else None
    for cfg in plan(args.system, args.limit):
        if only is not None and (cfg["workload"], cfg["batch"]) not in only:
            continue
        if not workload_path(cfg["workload"]).exists():
            log.warning("workload %s not built; skipped", cfg["workload"])
            continue
        recs = order_requests(read_jsonl(workload_path(cfg["workload"]))[: cfg["n"] or None], args.order)
        if all((cfg["workload"], cfg["batch"], rep) in done for rep in range(args.reps)):
            continue
        warm = recs[: cfg["batch"]] if args.order == "natural" else recs[: cfg["batch"]] + recs[-cfg["batch"]:]
        for ch in chunks(warm, cfg["batch"]):
            for sub in chunks(ch, SYSTEMS[args.system].get("max_chunk") or cfg["batch"]):
                sysobj.decide(sub)
        for rep in range(args.reps):
            if (cfg["workload"], cfg["batch"], rep) in done:
                continue
            info = meter.info()
            tok0 = len(getattr(sysobj, "tokens_out", []))
            mc = SYSTEMS[args.system].get("max_chunk")
            keep = [] if args.order == "length" and rep == 0 else None
            res, lat = run_config(sysobj, meter, recs, cfg["batch"], mc, keep)
            if keep:
                (rd / "preds").mkdir(exist_ok=True)
                append_jsonl(rd / "preds" / f"{args.system}.{cfg['workload']}.b{cfg['batch']}.jsonl",
                             [{"id": r["id"], "task": r["task"], "gold": r["gold"], "probs": p} for r, p in keep])
            gen = getattr(sysobj, "tokens_out", [])[tok0:]
            row = {"system": args.system, **{k: v for k, v in SYSTEMS[args.system].items() if k in ("kind", "precision")},
                   "workload": cfg["workload"], "batch": cfg["batch"], "rep": rep, "n": len(recs), **res,
                   "chunk_p50_s": float(np.percentile(lat, 50)), "chunk_p95_s": float(np.percentile(lat, 95)),
                   "other_processes": other_gpu_processes(info), "gpu_processes": info["processes"], "gpu": args.gpu,
                   "gpu_name": info["name"], "load_seconds": load_s,
                   "mean_output_tokens": float(np.mean(gen)) if gen else None,
                   "adapter": getattr(sysobj, "adapter", None),
                   "effective_batch": min(cfg["batch"], mc) if mc else cfg["batch"], "order": args.order,
                   "truncate": getattr(sysobj, "truncate", None)}
            append_jsonl(out, [row])
            log.info("%s %s b=%d rep %d: %.3f J/decision, %.1f decisions/s", args.system, cfg["workload"], cfg["batch"], rep,
                     res["joules_counter"] / len(recs), len(recs) / res["seconds"])
    qp = rd / "quality" / f"{args.system}.jsonl"
    if not args.skip_quality and not qp.exists():
        recs = read_jsonl(workload_path("quality"))[: args.limit * 5 if args.limit else None]
        if SYSTEMS[args.system].get("cap"):
            recs = recs[: SYSTEMS[args.system]["cap"] * 5]
        rows = []
        with meter.measure() as m:
            for ch in chunks(recs, LENGTH_BATCH):
                preds = [p for sub in chunks(ch, SYSTEMS[args.system].get("max_chunk") or len(ch)) for p in sysobj.decide(sub)]
                for r, p in zip(ch, preds):
                    rows.append({"id": r["id"], "task": r["task"], "gold": r["gold"], "probs": p})
        append_jsonl(qp, rows)
        (rd / "quality" / f"{args.system}.energy.json").write_text(json.dumps({**m.result, "n": len(rows), "gpu": args.gpu}))
        log.info("%s quality run: %d predictions", args.system, len(rows))


if __name__ == "__main__":
    main()
