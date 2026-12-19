#!/usr/bin/env bash
set -euo pipefail
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE=${1:?usage: launch_bridge.sh check|run|analyze [GPU_A GPU_B]}
A=${2:-0}; B=${3:-1}
cd "$P"; mkdir -p logs
MIXED="main:1,main:8,main:32,main:128"; SORTED="main:8,main:32,main:128"

gpu_free() { [[ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)" == "0" ]]; }

if [[ "$STAGE" == "check" || "$STAGE" == "run" ]]; then
  echo "== GPUs $A and $B"; nvidia-smi -i "$A,$B" --query-gpu=index,name,power.limit,memory.used --format=csv
  for g in "$A" "$B"; do gpu_free "$g" || { echo "STOP: GPU $g has compute processes (nvidia-smi)"; exit 1; }; done
  [[ "$A" != "$B" ]] || { echo "STOP: GPU_A and GPU_B must differ"; exit 1; }
  for f in "$P/../.venv/bin/activate.csh" \
           "$P/../.venv-train/bin/activate.csh" \
           "$P/../adapters/student_gemmaE2b/adapter_config.json" \
           data/workloads/main.jsonl data/workloads/quality.jsonl; do
    [[ -e "$f" ]] || { echo "STOP: missing $f"; exit 1; }
  done
  tcsh -c 'source activate_train.csh && python -m bp14.merge_student --check' || exit 1
  df -h "$P" | tail -1
  for s in bridge-gpuA bridge-gpuB bridge-finish; do
    if tmux has-session -t "$s" 2>/dev/null; then echo "STOP: tmux session $s exists (tmux kill-session -t $s)"; exit 1; fi
  done
  [[ -d results/bridge/energy ]] && echo "note: results/bridge exists; finished configurations are skipped (resume)"
  echo "CHECK OK"
  [[ "$STAGE" == "check" ]] && exit 0
fi

start() { tmux new-session -d -s "$1" tcsh; tmux send-keys -t "$1" "cd $P" Enter; tmux send-keys -t "$1" "$2" Enter; echo "started $1"; }
bench() {
  echo "source $1 && setenv CUDA_VISIBLE_DEVICES $3 && setenv VLLM_DISABLE_COMPILE_CACHE 1 && python -m bp14.bench --system $2 --gpu $3 --run-name $4 --configs $5 ${6:-} |& tee -a logs/bridge_$2.log"
}

if [[ "$STAGE" == "run" ]]; then
  rm -f logs/GPUA.done logs/GPUB.done
  start bridge-gpuA "$(bench activate_train.csh hf_gemma31b $A bridge $MIXED --idle); $(bench activate_train.csh hf_gemma31b $A bridge_sorted $SORTED '--order length --skip-quality'); $(bench activate_project.csh gemma_readout $A bridge $MIXED); $(bench activate_project.csh gemma_readout $A bridge_sorted $SORTED '--order length --skip-quality'); date > logs/GPUA.done; echo GPUA-DONE"
  start bridge-gpuB "source activate_train.csh && setenv CUDA_VISIBLE_DEVICES '' && python -m bp14.merge_student |& tee -a logs/bridge_merge.log; $(bench activate_train.csh student_gemmaE2b $B bridge $MIXED --idle); $(bench activate_train.csh student_gemmaE2b $B bridge_sorted $SORTED '--order length --skip-quality'); $(bench activate_project.csh vllm_gemmaE2b_student $B bridge $MIXED); $(bench activate_project.csh vllm_gemmaE2b_student $B bridge_sorted $SORTED '--order length --skip-quality'); date > logs/GPUB.done; echo GPUB-DONE"
  start bridge-finish "bash -c 'while [ ! -f logs/GPUA.done ] || [ ! -f logs/GPUB.done ]; do sleep 60; done'; source activate_project.csh && python -m bp14.bridge_analyze |& tee -a logs/bridge_analyze.log; echo BRIDGE-DONE |& tee -a logs/bridge_analyze.log"
  echo "Monitor: tmux attach -t bridge-gpuA | tail -f logs/bridge_*.log | the end is BRIDGE-DONE in logs/bridge_analyze.log"
  exit 0
fi

if [[ "$STAGE" == "analyze" ]]; then
  tcsh -c 'source activate_project.csh && python -m bp14.bridge_analyze' 2>&1 | tee -a logs/bridge_analyze.log; exit 0
fi
echo "unknown stage $STAGE"; exit 1
