#!/usr/bin/env bash
# Analysis and validation runs (after building the patched simulator).
#   1. traced runs of SM 0 with both components (default and MIO interval 0)
#   2. all-SM runs streamed through validate_allsm.py (nothing stored)
#   3. parse, analyze, build viewers
# usage: final_runs.sh <runs_root> <out_dir>
set -eo pipefail
ROOT=${1:-/root/engg/runs/final}
OUT=${2:-/root/engg/out/final}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/../issueviz
mkdir -p "$ROOT" "$OUT"
for wl in vectoradd gemm; do
  bash "$HERE/run_sim.sh" $wl "$ROOT/$wl/both" INSTRUCTION_ISSUE,WARP_STATE 0 >/dev/null
  cat "$ROOT/$wl/both/run_info.txt"
  bash "$HERE/run_sim.sh" $wl "$ROOT/$wl/both_mio0" INSTRUCTION_ISSUE,WARP_STATE 0 -gpgpu_mio_issue_interval=0 >/dev/null
  cat "$ROOT/$wl/both_mio0/run_info.txt"
done
for wl in vectoradd gemm; do
  PIPE_CMD="python3 $PY/validate_allsm.py" bash "$HERE/run_sim.sh" $wl "$ROOT/$wl/allsm" INSTRUCTION_ISSUE,WARP_STATE -1 >/dev/null
  cp "$ROOT/$wl/allsm/pipe_result.txt" "$OUT/validate_allsm_$wl.json"
  cat "$OUT/validate_allsm_$wl.json"
done
for wl in vectoradd gemm; do
  name=$([[ $wl == vectoradd ]] && echo vectorAdd || echo GEMM)
  for v in both both_mio0; do
    L=$ROOT/$wl/$v/simulation.log
    python3 "$PY/parse_trace.py" "$L" -o "$OUT/${wl}_$v.json" --name "$name"
    # raw grep counts for parser validation
    echo "$wl $v grep: issue=$(grep -c 'INSTRUCTION_ISSUE - Core 0 ' "$L") state=$(grep -c 'WARP_STATE - Core 0 ' "$L")" >> "$OUT/grep_counts.txt"
  done
  python3 "$PY/build_viewer.py" "$OUT/${wl}_both.json" -o "$OUT/timeline_${wl}.html"
done
python3 "$PY/analyze.py" "$OUT/vectoradd_both.json" "$OUT/gemm_both.json" -o "$OUT/results.json" > "$OUT/analysis.txt"
python3 "$PY/analyze.py" "$OUT/vectoradd_both_mio0.json" "$OUT/gemm_both_mio0.json" -o "$OUT/results_mio0.json" > "$OUT/analysis_mio0.txt"
cat "$OUT/grep_counts.txt"
echo FINAL_DONE
