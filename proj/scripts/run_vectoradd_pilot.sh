#!/usr/bin/env bash
# Pilot run of the bundled vector-add tutorial, run inside the slim container:
#   docker run --rm -v "$REPO:/gpgpu-sim" -v "$PROJ:/proj" -w /gpgpu-sim \
#     flashgpu-sim-slim:local bash /proj/scripts/run_vectoradd_pilot.sh notrace|trace|trace_nomio
# Mirrors tutorials/vectorAdd/run.sh but uses run/<mode>/ and times only the
# simulated binary. "trace" edits only the copied gpgpusim.config in run/trace/.
set -euo pipefail
mode=$1
limit=${LIMIT_SECONDS:-1800}
export CUDA_INSTALL_PATH=/usr/local/cuda
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
set +u; source /gpgpu-sim/setup_environment; set -u

T=/gpgpu-sim/tutorials/vectorAdd
D=$T/run/$mode
mkdir -p "$D"
cp -a /gpgpu-sim/configs/SM120_RTX5090/. "$D/"
make --no-print-directory -C "$T" TARGET="$D/vectorAdd"
ldd "$D/vectorAdd" | grep libcudart

if [[ $mode == trace* ]]; then
  sed -i -e 's/^-trace_enabled .*/-trace_enabled 1/' \
         -e 's/^-trace_components .*/-trace_components INSTRUCTION_ISSUE/' \
         -e 's/^-trace_sampling_core .*/-trace_sampling_core 0/' "$D/gpgpusim.config"
fi
# Ablation: disable the SM-wide MIO issue gate (mio_service_applies() is false).
if [[ $mode == trace_nomio ]]; then
  sed -i -e 's/^-gpgpu_mio_issue_interval .*/-gpgpu_mio_issue_interval 0/' "$D/gpgpusim.config"
fi
grep -n -e '^-trace_' -e '^-gpgpu_mio_issue_interval' "$D/gpgpusim.config"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS limit=${limit}s"

cd "$D"
TIMEFORMAT='wall_seconds=%R user_seconds=%U sys_seconds=%S'
set +e
{ time timeout "$limit" ./vectorAdd > simulation.log 2>&1 ; } 2> time.txt
rc=$?
set -e
echo "exit=$rc" >> time.txt
cat time.txt
ls -l simulation.log
