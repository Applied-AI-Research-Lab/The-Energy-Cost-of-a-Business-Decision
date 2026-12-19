#!/bin/tcsh -f
foreach M (Cloudflare/clef Cloudflare/clef-flash perplexity-ai/pplx-decider-v1.1-27b Qwen/Qwen3.8-27B-FP8 google/gemma-4-31B-it Qwen/Qwen3.5-2B google/gemma-4-E2B-it Qwen/Qwen3-0.6B)
  hf download $M
end
