#!/usr/bin/env bash
set -euo pipefail
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE=${1:?usage: launch_tmux.sh prepare|sanity|pilot|full|analyze}
cd "$P"; mkdir -p logs

case "$STAGE" in
  pilot) ARGS="--run-name pilot --limit 20 --reps 2"; IDLE="--idle --idle-seconds 60" ;;
  full)  ARGS="--run-name main"; IDLE="--idle" ;;
  bucketed) ARGS="--run-name bucketed --order length --skip-quality"; IDLE="--idle" ;;
  *) ARGS=""; IDLE="" ;;
esac

start() {
  local name=$1 cmd=$2
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "!! session $name already exists (attach or kill it: tmux kill-session -t $name)"; return
  fi
  tmux new-session -d -s "$name" tcsh
  tmux send-keys -t "$name" "cd $P" Enter
  tmux send-keys -t "$name" "$cmd" Enter
  echo "started $name"
}
log() { echo "logs/${STAGE}_$1.log"; }
bench() {
  local idle=""; [[ "${4:-}" == "first" ]] && idle="$IDLE"
  echo "source $1 && setenv CUDA_VISIBLE_DEVICES $3 && python -m bp14.bench --system $2 --gpu $3 $idle $ARGS ${5:-} |& tee -a $(log $2)"
}

if [[ "$STAGE" == "prepare" ]]; then
  start bp14-prep "source activate_project.csh && python -m bp14.data |& tee -a $(log data) && echo PREPARE-DONE"; exit 0
fi
if [[ "$STAGE" == "analyze" ]]; then
  start bp14-analyze "source activate_project.csh && python -m bp14.analyze --run-name main |& tee -a $(log analyze) && echo ANALYZE-DONE"; exit 0
fi
if [[ "$STAGE" == "sanity" ]]; then
  for g in 0 1 2 3; do
    start bp14-sanity$g "source activate_project.csh && nvidia-smi && setenv CUDA_VISIBLE_DEVICES $g && python -m bp14.bench --system mock --gpu $g --idle --idle-seconds 60 --limit 50 --reps 2 --run-name sanity --skip-quality |& tee -a $(log gpu$g); echo SANITY-DONE"
  done
  exit 0
fi

if [[ "$STAGE" == "full" ]]; then
  QR="source activate_project.csh && setenv VLLM_USE_DEEP_GEMM 0 && setenv VLLM_DISABLE_COMPILE_CACHE 1 && python -m bp14.bench --system qwen_readout $ARGS"
  start bp14-gpu0 "$(bench activate_clef.csh clef 0 first); $(bench activate_clef.csh clef_flash 0); setenv CUDA_VISIBLE_DEVICES 0 && $QR --gpu 0 --configs main:32 --skip-quality |& tee -a $(log qwen_readout_gpu0); echo GPU0-DONE"
  start bp14-gpu1 "setenv VLLM_USE_DEEP_GEMM 0; setenv VLLM_DISABLE_COMPILE_CACHE 1; setenv CUDA_VISIBLE_DEVICES 1 && $QR --gpu 1 --idle --configs main:8,main:1 --skip-quality |& tee -a $(log qwen_readout_gpu1); $(bench activate_project.csh qwen_gen 1); $(bench activate_project.csh qwen_think 1); echo GPU1-DONE"
  start bp14-gpu2 "setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_project.csh gemma_readout 2 first); $(bench activate_project.csh gemma_readout_fp8 2); $(bench activate_project.csh gemma_gen 2); $(bench activate_project.csh gemma_gen_fp8 2); setenv CUDA_VISIBLE_DEVICES 2 && $QR --gpu 2 --configs main:128 --skip-quality |& tee -a $(log qwen_readout_gpu2); echo GPU2-DONE"
  start bp14-gpu3 "$(bench activate_pplx.csh pplx 3 first); $(bench activate_train.csh student_qwen2b 3); $(bench activate_train.csh student_gemmaE2b 3); setenv CUDA_VISIBLE_DEVICES 3 && $QR --gpu 3 --configs len256:32,len1k:32,len4k:32 |& tee -a $(log qwen_readout_gpu3); echo GPU3-DONE"
  start bp14-finish "bash scripts/finish_after_run.sh |& tee -a logs/full_finish.log"
  echo "All sessions started. Monitor with: bash scripts/status.sh"
  exit 0
fi

if [[ "$STAGE" == "bucketed" ]]; then
  HF="--configs main:8,main:32,main:128"; VL="--configs main:32"
  start bp14b-gpu0 "$(bench activate_clef.csh clef 0 first "$HF"); echo GPU0-DONE"
  start bp14b-gpu1 "setenv VLLM_USE_DEEP_GEMM 0; setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_clef.csh clef_flash 1 first "$HF"); $(bench activate_project.csh qwen_gen 1 - "$VL"); $(bench activate_project.csh qwen_think 1 - "$VL"); $(bench activate_project.csh gemma_gen_fp8 1 - "$VL"); echo GPU1-DONE"
  start bp14b-gpu2 "setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_pplx.csh pplx 2 first "$HF"); $(bench activate_project.csh gemma_readout 2 - "$VL"); $(bench activate_project.csh gemma_readout_fp8 2 - "$VL"); echo GPU2-DONE"
  start bp14b-gpu3 "setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_train.csh student_qwen2b 3 first "$HF"); $(bench activate_train.csh student_gemmaE2b 3 - "$HF"); $(bench activate_project.csh gemma_gen 3 - "$VL"); echo GPU3-DONE"
  start bp14b-finish "bash scripts/finish_bucketed.sh |& tee -a logs/bucketed_finish.log"
  echo "All sessions started. Monitor with: bash scripts/status.sh"
  exit 0
fi

start bp14-gpu0 "$(bench activate_clef.csh clef 0 first); $(bench activate_clef.csh clef_flash 0); echo GPU0-DONE"
start bp14-gpu1 "setenv VLLM_USE_DEEP_GEMM 0; setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_project.csh qwen_readout 1 first); $(bench activate_project.csh qwen_gen 1); $(bench activate_project.csh qwen_think 1); echo GPU1-DONE"
start bp14-gpu2 "setenv VLLM_DISABLE_COMPILE_CACHE 1; $(bench activate_project.csh gemma_readout 2 first); $(bench activate_project.csh gemma_readout_fp8 2); $(bench activate_project.csh gemma_gen 2); $(bench activate_project.csh gemma_gen_fp8 2); echo GPU2-DONE"
start bp14-gpu3 "$(bench activate_pplx.csh pplx 3 first); $(bench activate_train.csh student_qwen2b 3); $(bench activate_train.csh student_gemmaE2b 3); echo GPU3-DONE"
echo "All sessions started. Monitor with: bash scripts/status.sh"
