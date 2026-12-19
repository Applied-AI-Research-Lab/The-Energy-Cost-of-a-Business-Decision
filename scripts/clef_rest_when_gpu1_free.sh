#!/usr/bin/env bash
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P"
idle=0
while [ $idle -lt 3 ]; do
  if pgrep -u "$USER" -f "[b]p14\.bench --system .*--gpu 1( |$)" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 20
done
echo "GPU1 free $(date); starting the rest of Clef"
tcsh -c 'source activate_clef.csh && setenv CUDA_VISIBLE_DEVICES 1 && python -m bp14.bench --system clef --gpu 1 --run-name main --configs main:128,len256:32,len1k:32,len4k:32' |& tee -a logs/full_clef_rest_gpu1.log
echo "CLEF-REST-DONE $(date)"
