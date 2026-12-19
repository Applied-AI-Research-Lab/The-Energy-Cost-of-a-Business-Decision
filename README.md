# The Energy Cost of a Business Decision

Code, workloads and results for the paper *The Energy Cost of a Business Decision: Decision Models versus Generative Language Models*.

The study measures the GPU energy per decision of twelve systems on one NVIDIA H100 NVL (power limit 400 W). It uses the NVML energy counter, five repetitions per configuration and idle-power subtraction. The twelve systems are:

- **Three decision models:** Clef 27B, Clef-flash and Perplexity Decider v1.1 27B.
- **Two in-house students:** Qwen3.5-2B and Gemma-4-E2B, fine-tuned with LoRA as a supervised reference.
- **Option-probability readouts and generative answers of two LLMs:** Gemma-4-31B in bf16 and FP8, and Qwen3.8-27B-FP8, the latter also with thinking.

The experiment varies batch size, request order (mixed vs length-sorted), input length, weight precision and serving stack. It also measures accuracy and confidence calibration on 2,000 labelled requests.

## Repository layout

| Path | Content |
|---|---|
| `bp14/` | Workload construction (`data.py`, `sources.py`), prompts, readout scorer, systems (`runners/`, `student.py`), NVML energy meter (`energy.py`), benchmark driver (`bench.py`), analysis (`analyze.py`), length-sorted comparison (`bucketing.py`), metrics and statistics |
| `tests/` | Unit tests (power-trace integration, mock NVML, run plans, ratios, Pareto frontier, carbon arithmetic, TOST) |
| `scripts/` | Environment setup, model download, server check, tmux launcher, end-of-run jobs, status |
| `analysis/` | Recalibration (temperature, Platt, isotonic; 20 × 2 cross-fitted halves), AUROC, coverage at 0.95 accuracy and bootstrap intervals (`recal_bp14.py`); median and gross energy (`gross_bp14.py`); outputs in `analysis/recomputed/` |
| `data/workloads/` | `quality` (2,000 labelled requests), `main` (first 1,000), `len256` / `len1k` / `len4k` (300 contract excerpts each); `manifest.json` with SHA-256 |
| `results/main/` | Mixed-order run: `energy/` (one row per repetition), `idle/` (per GPU), `quality/` (predictions with probabilities, and quality-run energy), `tables/` |
| `results/bucketed/` | Length-sorted run: `energy/`, `idle/`, `preds/` (predictions per configuration), `tables/` |
| `bridge/` | Serving-stack comparison: the same two models measured in Hugging Face transformers and in vLLM (own `bp14/` package, launcher, `results/bridge`, `results/bridge_sorted`, logs) |
| `logs/` | Logs of the data build, the mixed-order run and the length-sorted run |

## Workloads

| Task | Source | Licence | Options |
|---|---|---|---|
| `banking77` | PolyAI `task-specific-datasets`, `banking_data` | CC BY 4.0 | 77 |
| `bitext` | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | CDLA-Sharing-1.0 | 27 |
| `tw_sentiment` | `zeroshot/twitter-financial-news-sentiment` | MIT | 3 |
| `tw_topic` | `zeroshot/twitter-financial-news-topic` | MIT | 20 |
| `cfpb` | `davidheineman/consumer-finance-complaints-large` (CFPB Consumer Complaint Database, complaints received July 2023 to May 2024, product category) | Public domain | 11 |
| contracts | `theatticusproject/cuad` (CUAD v1), excerpts of exactly 256, 1,024 and 4,096 tokens with a clause question | CC BY 4.0 | 2 |

The quality set has 400 requests per task, interleaved so that every prefix contains all five tasks. The texts remain under the licences of the original datasets. `python -m bp14.data` rebuilds the workloads from the sources, and `manifest.json` gives their SHA-256.

## Systems

| Name | Model | Precision, stack |
|---|---|---|
| `clef`, `clef_flash` | `Cloudflare/clef`, `Cloudflare/clef-flash` | bf16, HF (batch 128 as 4 sub-batches of 32) |
| `pplx` | `perplexity-ai/pplx-decider-v1.1-27b` | bf16, HF |
| `student_qwen2b`, `student_gemmaE2b` | `Qwen/Qwen3.5-2B`, `google/gemma-4-E2B-it` with LoRA adapters | bf16, HF |
| `gemma_readout`, `gemma_readout_fp8` | `google/gemma-4-31B-it` option-probability readout | bf16 / FP8, vLLM |
| `gemma_gen`, `gemma_gen_fp8` | `google/gemma-4-31B-it` JSON answer with stated confidence | bf16 / FP8, vLLM |
| `qwen_readout`, `qwen_gen` | `Qwen/Qwen3.8-27B-FP8` readout and generative answer | FP8, vLLM |
| `qwen_think` | `Qwen/Qwen3.8-27B-FP8` with thinking (low effort; temperature 1.0, top-p 0.95, top-k 20, at most 4,096 tokens) | FP8, vLLM |

Bridge systems (`bridge/`):
- `hf_gemma31b` is the Gemma-4-31B readout in HF with the students' scorer.
- `vllm_gemmaE2b_student` is the Gemma-4-E2B student, with its adapter merged, served as a vLLM readout.

Each is compared with its counterpart from the main study, which is re-measured in the same session.

### Student adapters

The two LoRA adapters are distributed as assets of the GitHub release of this repository (`student_qwen2b.zip`, `student_gemmaE2b.zip`, PEFT 0.21.2). Unzip them into `adapters/`, giving `adapters/student_qwen2b/` and `adapters/student_gemmaE2b/`. To use another location, set `BP14_ADAPTER_QWEN2B` and `BP14_ADAPTER_GEMMAE2B`.

Training setup:
- multi-task training over the five tasks on 55,000 examples (25,000 gold labels and 30,000 Clef labels on unlabelled pool items);
- the numbered-option prompt, with the loss on the option-number tokens only;
- LoRA rank 16, alpha 32, dropout 0.05, on all linear layers;
- one epoch, AdamW, learning rate 2e-4, 3% warm-up, cosine decay, batches of 16, at most 2,048 tokens.

## Measurement

- **Energy:** NVML `nvmlDeviceGetTotalEnergyConsumption` before and after each repetition. A 10 Hz power trace, integrated with the trapezoid rule, serves as a cross-check.
- **Idle power:** measured per GPU for 300 s before any model is loaded. Net energy = counter − idle power × time.
- **Repetitions:** one warm-up batch per configuration (two for length-sorted runs), then five measured repetitions. Batch-1 runs and thinking use the first 200 requests.
- **Isolation:** one system per GPU at a time. Other compute processes on the GPU are logged in every row (`other_processes`).
- **vLLM:** prefix caching is on and is reset before every repetition.
- **`--gpu`:** the physical GPU index, because NVML ignores `CUDA_VISIBLE_DEVICES`.

## Setup

Python 3.12 environments are created with `uv`. torch 2.13.0 is pinned to CUDA 12.9 builds, and vLLM 0.31.0 is used.

```bash
tcsh scripts/setup_server.csh
tcsh scripts/download_models.csh
tcsh scripts/check_server.csh
```

The environments:
- `.venv`: vLLM, analysis.
- `.venv-clef`: transformers 5.10.2.
- `.venv-pplx`: transformers 5.17.0.
- `.venv-train`: students and HF readout; transformers 5.17.0 and PEFT.

No API keys are needed.

## Running

Run from the repository root, only when the GPUs are not shared:

```bash
bash scripts/launch_tmux.sh prepare
bash scripts/launch_tmux.sh full
bash scripts/launch_tmux.sh bucketed
```

What each step does:
- **`full`:** starts one tmux session per GPU for the mixed-order run. The Qwen3.8 readout's configurations are split over the four GPUs. A final job then writes `results/main/tables`.
- **`clef_rest_when_gpu1_free.sh`:** measures Clef's remaining configurations on GPU 1 after its batch-128 run hit out-of-memory (see `logs/full_clef_rest_gpu1.log`).
- **`bucketed`:** runs the length-sorted comparison (HF systems at batch 8 / 32 / 128, vLLM systems at batch 32) and writes `results/bucketed/tables`.

Serving-stack comparison, on two free GPUs:

```bash
cd bridge
bash scripts/launch_bridge.sh check 0 1
bash scripts/launch_bridge.sh run 0 1
```

This uses the environments of the repository root and writes `bridge/results/bridge/summary.{json,csv}`.

Analysis only (CPU):

```bash
python -m bp14.analyze --run-name main
python -m bp14.bucketing
(cd bridge && python -m bp14.bridge_analyze)
python analysis/recal_bp14.py
python analysis/gross_bp14.py
```

## Tables

| File | Content |
|---|---|
| `results/main/tables/energy.csv` | Net and gross J per decision (mean, SD, CV), decisions/s, latency, trace–counter agreement, sharing check |
| `results/main/tables/ratios.csv` | Generative / decision energy ratios with bootstrap intervals |
| `results/main/tables/quality.csv` | Accuracy, macro-F1, ECE (15 equal-mass bins) |
| `results/main/tables/fp8.csv` | FP8 saving, accuracy difference with 90% interval, TOST ±1 point |
| `results/main/tables/frontier.csv` | Accuracy vs net energy, Pareto flags, correct decisions per kJ |
| `results/main/tables/carbon.csv` | kWh (PUE 1.1 / 1.3 / 1.6), kg CO₂e, electricity and GPU-time cost per million decisions |
| `results/bucketed/tables/bucketing*.csv` | Length-sorted vs mixed order: energy, throughput, answer agreement |
| `bridge/results/bridge/summary.*` | Same model in both stacks: energy per configuration, stack ratios, answer agreement, anchors |
| `analysis/recomputed/recal.*` | Calibration before and after recalibration, AUROC, coverage at 0.95 accuracy |
| `analysis/recomputed/gross_median.csv` | Median and gross energy per configuration |

The carbon factors in `bp14/config.py` are a sensitivity range. The paper uses the EEA 2022 grid intensities (EU-27 258, Greece 394, France 74 g CO₂e/kWh).

## Licence

Code: Apache License 2.0. Data: licences of the original datasets (see above).
