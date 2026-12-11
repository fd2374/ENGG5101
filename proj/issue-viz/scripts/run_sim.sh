#!/usr/bin/env bash
# Run one FlashGPU-Sim experiment with a chosen trace configuration.
#
# usage: run_sim.sh <vectoradd|gemm> <outdir> <components|none> [core] [-opt=value ...]
#   components: comma-separated trace components, e.g. INSTRUCTION_ISSUE,WARP_STATE
#   core:       SM to sample (default 0, -1 = all SMs)
#   -opt=value: gpgpusim.config overrides, e.g. -gpgpu_mio_issue_interval=0
# Environment: FGS (simulator checkout), OMP_NUM_THREADS (default 8),
#              PIPE_CMD (optional: pipe stdout through this command instead of
#              writing simulation.log, used for all-SM validation runs).
set -eo pipefail

WORKLOAD=$1; OUT=$2; COMPONENTS=$3; CORE=${4:-0}
shift 4 || shift $#
FGS=${FGS:-/root/engg/fgs}
CFG=${CFG:-SM120_RTX5090}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-12.8}
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
if [[ "${GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN:-}" != "1" ]]; then
  pushd "$FGS" >/dev/null; source setup_environment >/dev/null; popd >/dev/null
fi
BIN=/root/engg/bin
mkdir -p "$BIN" "$OUT"
OUT=$(cd "$OUT" && pwd)

case "$WORKLOAD" in
  vectoradd)
    [[ -x $BIN/vectorAdd ]] || make --no-print-directory -C "$FGS/tutorials/vectorAdd" TARGET="$BIN/vectorAdd"
    RUNDIR=$OUT
    cp -a "$FGS/configs/$CFG/." "$RUNDIR/"
    cp "$BIN/vectorAdd" "$RUNDIR/"
    EXE=./vectorAdd
    ;;
  gemm)
    G=$BIN/gemm/launchers
    if [[ ! -x $G/kernel_tma_gemm_launch1 ]]; then
      mkdir -p "$G" "$BIN/gemm/data"
      cp -a "$FGS/tutorials/triton-gemm/trace/launchers/." "$G/"
      cp -a "$FGS/tutorials/triton-gemm/trace/data/." "$BIN/gemm/data/"
      make --no-print-directory -C "$G" -f kernel_tma_gemm_launch1_Makefile
    fi
    mkdir -p "$OUT/launchers" "$OUT/data"
    cp -a "$BIN/gemm/data/." "$OUT/data/"
    cp -a "$G/kernel_tma_gemm_launch1" "$G/kernel_tma_gemm_launch1_kernel.fatbin" \
          "$G/kernel_tma_gemm_launch1_kernel.ptx" "$G/kernel_tma_gemm_launch1_kernel.ptxinfo" "$OUT/launchers/"
    RUNDIR=$OUT/launchers
    cp -a "$FGS/configs/$CFG/." "$RUNDIR/"
    EXE=./kernel_tma_gemm_launch1
    ;;
  *) echo "unknown workload $WORKLOAD" >&2; exit 2 ;;
esac

C=$RUNDIR/gpgpusim.config
setopt() {  # setopt -name value
  if grep -q -- "^$1 " "$C"; then sed -i "s|^$1 .*|$1 $2|" "$C"; else echo "$1 $2" >> "$C"; fi
}
if [[ "$COMPONENTS" == "none" ]]; then
  setopt -trace_enabled 0
else
  setopt -trace_enabled 1
  setopt -trace_components "$COMPONENTS"
  setopt -trace_sampling_core "$CORE"
fi
for kv in "$@"; do setopt "${kv%%=*}" "${kv#*=}"; done

cd "$RUNDIR"
START=$(date +%s.%N)
if [[ -n "${PIPE_CMD:-}" ]]; then
  $EXE 2>&1 | eval "$PIPE_CMD" > "$OUT/pipe_result.txt"
else
  $EXE > "$OUT/simulation.log" 2>&1
fi
END=$(date +%s.%N)
WALL=$(awk "BEGIN{printf \"%.3f\", $END-$START}")
LOGB=$( [[ -f $OUT/simulation.log ]] && stat -c %s "$OUT/simulation.log" || echo 0 )
echo "workload=$WORKLOAD components=$COMPONENTS core=$CORE threads=$OMP_NUM_THREADS wall_s=$WALL log_bytes=$LOGB overrides=$*" | tee "$OUT/run_info.txt"
