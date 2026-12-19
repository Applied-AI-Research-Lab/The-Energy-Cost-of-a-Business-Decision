#!/bin/tcsh -f
echo "== GPUs";  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
echo "== disk";  df -h . | tail -1
foreach V (.venv .venv-clef .venv-pplx .venv-train)
  echo "== $V"
  $V/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), '| transformers', transformers.__version__)"
end
.venv/bin/python -c "import vllm; print('vllm', vllm.__version__)"
echo "== students load in .venv-train (config + architecture class)"
.venv-train/bin/python -c "import peft; from transformers import AutoConfig; [print(m, AutoConfig.from_pretrained(m).architectures) for m in ('Qwen/Qwen3.5-0.8B','Qwen/Qwen3.5-2B','Qwen/Qwen3.5-4B','google/gemma-4-E2B-it','google/gemma-4-E4B-it')]"
.venv-pplx/bin/python -c "import fla; print('flash-linear-attention ok')"
echo "== readout tokenizers (Qwen3.8, Gemma-4)"
setenv PYTHONPATH $cwd
.venv/bin/python -m bp14.check_tokenizers
echo "== models in shared cache"
hf cache ls | egrep -i "clef|pplx-decider|Qwen3.8-27B-FP8|gemma-4-31B|Qwen3.5-|gemma-4-E|ModernBERT" || true
