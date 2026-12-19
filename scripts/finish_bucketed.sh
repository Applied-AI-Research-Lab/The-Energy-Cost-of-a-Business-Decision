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
tcsh -c 'source activate_project.csh && python -m bp14.bucketing' |& tee -a logs/bucketed_analyze.log
echo "BUCKETED-DONE $(date)" | tee -a logs/bucketed_analyze.log
