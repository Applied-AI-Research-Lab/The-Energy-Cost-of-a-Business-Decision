#!/usr/bin/env bash
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P"
sleep 180
idle=0
while [ $idle -lt 4 ]; do
  if pgrep -u "$USER" -f "[b]p14\.bench --system" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 30
done
echo "benchmarks finished $(date)"
bash scripts/status.sh > logs/full_status_final.txt 2>&1
tcsh -c 'source activate_project.csh && python -m bp14.analyze --run-name main' |& tee -a logs/full_analyze.log
echo "FINISH-DONE $(date)" | tee -a logs/full_analyze.log
