# ENGG5101 Final Project (Group 5)

**Visualizing Instruction Issue and Stalls in FlashGPU-Sim**

He Danyang, Sun Shengyao, Zhang Hengyuan

We add a per-warp, per-cycle `WARP_STATE` trace to FlashGPU-Sim, parse it together with the
existing `INSTRUCTION_ISSUE` events, and render an interactive issue/stall timeline. The report
measures how much of each warp's time the original trace leaves unexplained and what fills the
zero-issue windows of a vector-add and a TMA-based GEMM kernel.

## Layout

| Path | Contents |
| --- | --- |
| `proj/submission/ENGG5101_Group5_Report.pdf` | Final report (IEEE two-column, 6 pages) |
| `proj/issue-viz/` | Simulator patch, trace parser, analysis, figure and viewer scripts, results (see its README) |
| `proj/issue-viz/results/timeline_*.html` | Self-contained interactive timelines; open in a browser |
| `proj/report/` | LaTeX source, bibliography and figures of the report |
| `proj/ENGG5101_Proposal_Group5.pdf` | Project proposal |
| `proj/notes/`, `proj/scripts/`, `proj/env/` | Pilot study notes, pilot scripts, slim Docker build file |
| `proj/FlashGPU-Sim` | Submodule: upstream FlashGPU-Sim at the commit the patch applies to |

## Getting the simulator

```bash
git clone --recursive https://github.com/fd2374/ENGG5101.git
cd ENGG5101/proj/FlashGPU-Sim
git apply ../issue-viz/patch/warp_state.patch
```

Build and run steps, and the commands that regenerate every number in the report, are in
[`proj/issue-viz/README.md`](proj/issue-viz/README.md).
