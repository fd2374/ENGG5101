# issueviz: issue and stall timelines for FlashGPU-Sim

ENGG 5101 final project, Group 5 (He Danyang, Sun Shengyao, Zhang Hengyuan).

issueviz turns FlashGPU-Sim's per-cycle trace records for one SM into a
self-contained interactive timeline (one lane per warp slot, Konata-style),
pprof-style summary tables, and a low-issue window analysis.

## Contents

| Path | What it is |
| --- | --- |
| `patch/warp_state.patch` | FlashGPU-Sim patch (commit `291fbe1`): adds the `WARP_STATE` trace component and per-SM committed warp-instruction counts |
| `issueviz/parse_trace.py` | One-pass parser: log -> compact JSON (one SM, optional cycle range) |
| `issueviz/build_viewer.py`, `viewer_template.html` | Embeds the JSON into a single HTML file with no external dependencies |
| `issueviz/analyze.py` | Validation, low-issue windows, coverage, record/state cross-tab |
| `issueviz/validate_allsm.py` | Streams an all-SM run and checks it against the simulator's counters |
| `issueviz/figures.py` | Report figures (matplotlib) |
| `issueviz/report_numbers.py`, `summarize_bench.py` | Numbers and table rows quoted in the report |
| `scripts/run_sim.sh` | Runs vectorAdd or the Triton GEMM replay with a chosen trace configuration |
| `scripts/bench.sh`, `scripts/final_runs.sh` | Overhead benchmark; analysis and validation runs |
| `scripts/package.sh` | Collects results and builds the submission folder |
| `results/` | Analysis outputs, all-SM validation, benchmark results, and the two interactive timelines (`timeline_*.html`, open directly in a browser) |

## Quick start

```bash
# 1. patch and build FlashGPU-Sim (CUDA 12.8, GCC with C++17/OpenMP)
cd FlashGPU-Sim && git apply ../issue-viz/patch/warp_state.patch
export CUDA_INSTALL_PATH=/usr/local/cuda-12.8 && source setup_environment && make -j

# 2. run a workload with both trace components on SM 0
FGS=$PWD bash ../issue-viz/scripts/run_sim.sh vectoradd runs/va INSTRUCTION_ISSUE,WARP_STATE 0

# 3. parse, view, analyze
python3 ../issue-viz/issueviz/parse_trace.py runs/va/simulation.log -o va.json --name vectorAdd
python3 ../issue-viz/issueviz/build_viewer.py va.json -o timeline_vectoradd.html   # open in a browser
python3 ../issue-viz/issueviz/analyze.py va.json
```

Trace options go into `gpgpusim.config` (`run_sim.sh` sets them):

```text
-trace_enabled 1
-trace_components INSTRUCTION_ISSUE,WARP_STATE
-trace_sampling_core 0
```

`WARP_STATE` prints one record per scheduler per cycle:
`iss=<0|1> ws=<warp>:<code>,...`, where `code` indexes `warp_stall_reason_t`
in base 36 and `z` marks a functionally finished warp that still holds its slot
(drain).

## Reproducing the report

```bash
export FGS=/path/to/patched/FlashGPU-Sim
bash scripts/bench.sh                      # 3 reps x 4 trace configs x 2 workloads -> bench_results.txt
bash scripts/final_runs.sh runs out        # traced runs, MIO-interval-0 runs, all-SM validation, parse, analyze
python3 issueviz/figures.py --va out/vectoradd_both.json --gemm out/gemm_both.json \
    --results out/results.json --outdir ../report/figs --gemm-zoom 32000:34000
python3 issueviz/report_numbers.py out/results.json out/results_mio0.json \
    out/vectoradd_both.json out/gemm_both.json
```

The simulator is deterministic, so these runs reproduce the report's counts exactly;
wall-clock times depend on the host.

## Viewer

Scroll to zoom, drag to pan, double-click to reset. Filters restrict cycles,
schedulers and warps; a click on a legend entry highlights one state group.
The tables below the timeline (states, issue-trace records, top PCs, lowest-issue
windows) are recomputed for the visible range.
