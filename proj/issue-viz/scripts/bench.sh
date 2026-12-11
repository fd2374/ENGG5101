#!/usr/bin/env bash
# Logging-overhead benchmark: each workload x trace configuration x repetition,
# run sequentially so wall-clock times are comparable.
# usage: bench.sh <runs_root> [reps]
set -eo pipefail
ROOT=${1:-/root/engg/runs/bench}
REPS=${2:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT"
for rep in $(seq 1 "$REPS"); do
  for wl in vectoradd gemm; do
    for cfg in none INSTRUCTION_ISSUE WARP_STATE INSTRUCTION_ISSUE,WARP_STATE; do
      tag=$(echo "$cfg" | sed 's/INSTRUCTION_ISSUE/II/; s/WARP_STATE/WS/; s/,/+/')
      out=$ROOT/$wl/${tag}_r$rep
      bash "$HERE/run_sim.sh" "$wl" "$out" "$cfg" 0 >/dev/null
      cat "$out/run_info.txt"
    done
  done
done | tee "$ROOT/bench_results.txt"
# Extra analysis runs: MIO issue interval disabled (both components)
for wl in vectoradd gemm; do
  out=$ROOT/$wl/II+WS_mio0
  bash "$HERE/run_sim.sh" "$wl" "$out" INSTRUCTION_ISSUE,WARP_STATE 0 -gpgpu_mio_issue_interval=0 >/dev/null
  cat "$out/run_info.txt"
done | tee "$ROOT/mio0_results.txt"
echo BENCH_DONE
