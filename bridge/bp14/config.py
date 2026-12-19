from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
TASKS_DIR = DATA_DIR / "tasks"
WORKLOADS_DIR = DATA_DIR / "workloads"
RECORDS_DIR = DATA_DIR / "records"
RESULTS_ROOT = PROJECT_ROOT / "results"

SEED = 20261010
SOURCE_TASKS = ["banking77", "bitext", "tw_sentiment", "tw_topic", "cfpb"]
TASKS = SOURCE_TASKS
IN_DOMAIN, HELD_OUT = SOURCE_TASKS, []
N_TRAIN, N_VAL, N_TEST = 0, 0, 400
POOL = {t: 0 for t in SOURCE_TASKS}
CFPB_MIRROR = "davidheineman/consumer-finance-complaints-large"
CFPB_DATE_MIN, CFPB_DATE_MAX = "2023-07-01", "2024-05-31"
TEXT_MAX_TOKENS, TEXT_MAX_CHARS = 1500, 6000
QUALITY_N, MAIN_N, LENGTH_N = 2000, 1000, 300
LENGTHS = {"len256": 256, "len1k": 1024, "len4k": 4096}
LENGTH_BATCH = 32
BATCHES = [1, 8, 32, 128]
BATCH1_CAP = 200
REPS = 5
IDLE_SECONDS = 300
TRACE_HZ = 10
LENGTH_TOKENIZER = "Qwen/Qwen3-0.6B"

SYSTEMS = {
    "clef":              {"kind": "clef", "model": "Cloudflare/clef", "precision": "bf16", "gpu": 0,
                          "max_chunk": 32},
    "clef_flash":        {"kind": "clef", "model": "Cloudflare/clef-flash", "precision": "bf16", "gpu": 0},
    "qwen_readout":      {"kind": "vllm_readout", "model": "Qwen/Qwen3.8-27B-FP8", "precision": "fp8", "gpu": 1},
    "qwen_gen":          {"kind": "vllm_gen", "model": "Qwen/Qwen3.8-27B-FP8", "precision": "fp8", "gpu": 1},
    "qwen_think":        {"kind": "vllm_think", "model": "Qwen/Qwen3.8-27B-FP8", "precision": "fp8", "gpu": 1,
                          "cap": 200, "batches": [8, 32, 128], "lengths": False},
    "gemma_readout":     {"kind": "vllm_readout", "model": "google/gemma-4-31B-it", "precision": "bf16", "gpu": 2},
    "gemma_readout_fp8": {"kind": "vllm_readout", "model": "google/gemma-4-31B-it", "precision": "fp8", "gpu": 2},
    "gemma_gen":         {"kind": "vllm_gen", "model": "google/gemma-4-31B-it", "precision": "bf16", "gpu": 2},
    "gemma_gen_fp8":     {"kind": "vllm_gen", "model": "google/gemma-4-31B-it", "precision": "fp8", "gpu": 2},
    "pplx":              {"kind": "pplx", "model": "perplexity-ai/pplx-decider-v1.1-27b", "precision": "bf16", "gpu": 3},
    "student_qwen2b":    {"kind": "student", "model": "Qwen/Qwen3.5-2B", "precision": "bf16", "gpu": 3,
                          "adapter_env": "BP14_ADAPTER_QWEN2B"},
    "student_gemmaE2b":  {"kind": "student", "model": "google/gemma-4-E2B-it", "precision": "bf16", "gpu": 3,
                          "adapter_env": "BP14_ADAPTER_GEMMAE2B"},
    "mock":              {"kind": "mock", "model": None, "precision": "none", "gpu": 0},
}
MERGED_STUDENT_DIR = PROJECT_ROOT / "models" / "gemmaE2b-student-merged"
BRIDGE = {
    "hf_gemma31b":           {"kind": "hf_readout", "model": "google/gemma-4-31B-it", "precision": "bf16",
                              "max_chunk": 8, "truncate": False, "cached_chunk": 16, "lengths": False},
    "vllm_gemmaE2b_student": {"kind": "vllm_readout", "model": str(MERGED_STUDENT_DIR), "precision": "bf16",
                              "truncate": True, "lengths": False},
}
SYSTEMS.update(BRIDGE)
for _s in ("gemma_readout", "student_gemmaE2b"):
    SYSTEMS[_s]["lengths"] = False
BRIDGE_MIXED = "main:1,main:8,main:32,main:128"
BRIDGE_SORTED = "main:8,main:32,main:128"

DEFAULT_ADAPTERS = {
    "BP14_ADAPTER_QWEN2B": str(PROJECT_ROOT.parent / "adapters" / "student_qwen2b"),
    "BP14_ADAPTER_GEMMAE2B": str(PROJECT_ROOT.parent / "adapters" / "student_gemmaE2b"),
}

GRID_KG_PER_KWH = {"EU27": 0.25, "Greece": 0.35, "low_carbon": 0.05}
PUE = [1.1, 1.3, 1.6]
ELECTRICITY_USD_PER_KWH = 0.15
GPU_HOUR_USD = 2.50
JEV_USD_PER_M_INPUT = 0.042

READOUT_TOP_LOGPROBS = 64
READOUT_PRUNE = 1e-5
VLLM_MAX_MODEL_LEN = 8192
VLLM_GPU_MEM = float(os.environ.get("VLLM_GPU_MEM", "0.90"))
THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 4096, "reasoning_effort": "low"}
GEN_MAX_TOKENS = 96
BOOTSTRAP_N = 10000
TOST_MARGIN = 0.01

HF_MODELS = {"mac_readout": "Qwen/Qwen3-0.6B", "qwen": "Qwen/Qwen3.8-27B-FP8", "gemma": "google/gemma-4-31B-it",
             "clef": "Cloudflare/clef", "clef_flash": "Cloudflare/clef-flash", "pplx": "perplexity-ai/pplx-decider-v1.1-27b"}
STUDENTS = {"qwen2b": "Qwen/Qwen3.5-2B", "gemmaE2b": "google/gemma-4-E2B-it"}
LORA = {"r": 16, "alpha": 32, "dropout": 0.05}
TRAIN = {"epochs": 1, "lr": 2e-4, "batch_size": 16, "grad_accum": 1, "max_len": 2048, "warmup_ratio": 0.03,
         "weight_decay": 0.0}
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def results_dir(run_name: str = "main") -> Path:
    return RESULTS_ROOT / run_name


def raw_path(run_name: str, model: str, task: str, condition: str) -> Path:
    return results_dir(run_name) / "raw" / model / task / f"{condition}.jsonl"


def records_path(task: str, condition: str) -> Path:
    return RECORDS_DIR / task / f"{condition}.jsonl"


def workload_path(name: str) -> Path:
    return WORKLOADS_DIR / f"{name}.jsonl"


def run_name(r: dict) -> str:
    return f"{r['student']}-{r['arm']}-s{r['seed']}"


def conditions_for(task: str, model: str) -> list[str]:
    return ["test"]
