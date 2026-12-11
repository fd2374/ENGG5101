# Pilot findings: instruction issue and stall tracing in FlashGPU-Sim

Date: 2026-10-09. Scope narrowed mid-task (time budget ~30 min): source facts for the
three `INSTRUCTION_ISSUE` events, how to enable the component, and a vector-add run with
and without tracing. Triton GEMM skipped. No simulator source was modified.

## Simulator version

- Repo: https://github.com/FlashGPU-Sim/FlashGPU-Sim (default branch `flash`)
- Commit: `291fbe172332eb481556632a79eb9cfc93cf46bf` (2026-10-09, "Merge pull request #42
  from Griffindorr/fix/aarch64-host-support")
- Local checkout: `proj/FlashGPU-Sim/`

```bash
cd ~/Personal/Courses/ENGG5101/proj
git clone https://github.com/FlashGPU-Sim/FlashGPU-Sim.git
git -C FlashGPU-Sim log -1 --format='%H %cd %s'
```

## 1. INSTRUCTION_ISSUE events (from source)

All three are printed by the `SCHED_ISSUE_TRACE` macro inside `scheduler_unit::cycle()`
(`src/gpgpu-sim/shader.cc:2341`).

| Event | Emitted at | When |
| --- | --- | --- |
| `ISSUE` | `src/gpgpu-sim/shader.cc:2780-2782` | A warp examined by the scheduler this cycle actually issued its next instruction to an execution-unit register set (`warp_inst_issued` is true). |
| `STALL_SCOREBOARD` | `src/gpgpu-sim/shader.cc:2758-2765` | The warp's next instruction is current (PC matches the SIMT stack) but fails the issue-readiness check at `shader.cc:2465-2469`; `prod=` is the dominant producer class of the colliding register from `Scoreboard::getCollisionType` (`src/gpgpu-sim/scoreboard.cc:232`). |
| `STALL_READY_NO_ISSUE` | `src/gpgpu-sim/shader.cc:2792-2797` | The warp's instruction did not issue, yet it is current, has no scoreboard collision, and (if a `bar`) its named barrier is ready; in practice this means no free execution-unit slot or a dual-issue restriction. |

Readiness check that decides between the two stall events (`shader.cc:2465-2469`):

```cpp
if (!m_scoreboard->checkCollision(warp_id, pI) &&
    (pI->op != BARRIER_OP ||
     m_shader->named_barrier_issue_ready(warp_id)) &&
    shared_load_issue_ready && shared_store_issue_ready &&
    mio_issue_ready) {
```

Condition for `STALL_READY_NO_ISSUE` (`shader.cc:2792-2797`):

```cpp
} else if (SHADER_DTRACE(INSTRUCTION_ISSUE) && current_inst &&
           !m_scoreboard->checkCollision(warp_id, pI) &&
           (pI->op != BARRIER_OP ||
            m_shader->named_barrier_issue_ready(warp_id))) {
  SCHED_ISSUE_TRACE(pI, warp_id, (*iter)->get_dynamic_warp_id(),
                    "STALL_READY_NO_ISSUE", "-");
}
```

### Output format (from source)

The prefix comes from `SCHED_GPPRINTF_COMPONENT` (`src/gpgpu-sim/shader_trace.h:59-70`, with
`SIM_PRINT_STR` at `src/trace.h:95`). The body comes from `SCHED_ISSUE_TRACE`
(`src/gpgpu-sim/shader_trace.h:88-101`):

```text
GPGPU-Sim Cycle <cycle>: INSTRUCTION_ISSUE - Core <sm> - Scheduler <sched> - warp=<warp_slot> dyn=<dynamic_warp_id> event=<ISSUE|STALL_SCOREBOARD|STALL_READY_NO_ISSUE> op=<op class> pc=0x<pc> prod=<producer or -> | <PTX instruction text>
```

`<cycle>` is `gpu_sim_cycle + gpu_tot_sim_cycle`. `op` is mapped by
`Trace::instruction_issue_op_name` (`src/trace.cc`), e.g. `SP`, `INT`, `ALU`, `LD`, `ST`, `MMA`, `TMA`, `OTHER`.
`prod` is `MEM_GLOBAL`, `MEM_SHARED`, `TENSOR`, `SP_INT`, `SFU`, `TMA`, `TENSOR_MAP` or `OTHER`
(`Trace::instruction_issue_producer_name`). It is `-` for the other two events.

### Caveats for the proposal (already visible in the code; not investigated further)

- **Not every warp is recorded every cycle.** The scheduler loop stops at the first warp
  that issues (`break` at `shader.cc:2824`). Warps after it in priority order produce no
  record, so a warp that was ready but simply not selected is **not** traced as
  `STALL_READY_NO_ISSUE`. Warps that never enter the inner loop also produce no record:
  those waiting at a barrier, with an empty instruction buffer, or held by TMA/tensormap
  (`while` guard, `shader.cc:2401-2405`). `docs/tracing.md` says this too: the component
  "does not cover every stall cause".
- **`STALL_SCOREBOARD` is not purely a scoreboard stall.** It is emitted when any part of
  the readiness check fails (named barrier, shared-memory or MIO issue gates as well as a
  scoreboard collision). When there is no collision, `getCollisionType` returns its
  default `PROD_OTHER`, so `prod=OTHER` is ambiguous. In the non-barrier cases the same
  warp also gets a `STALL_READY_NO_ISSUE` record in the same cycle. §3 confirms this for
  vector-add, from the source and with an ablation run.
- The per-warp, per-cycle stall classification (`Warp Stall Breakdown` statistics,
  `shader.cc:2837-2981`) covers **all** warps every cycle, but it only goes into the
  end-of-run counters and is not traced.

### Enabling the component and limiting its scope

- Compile time: tracing is compiled in when `TRACE=1`, the top-level default (`Makefile:86`,
  `export TRACE?=1`), which defines `TRACING_ON`.
- Runtime: options go in the run directory's `gpgpusim.config` and are registered at
  `src/gpgpu-sim/gpu-sim.cc:1246-1260`. There are no command-line flags.

  ```text
  -trace_enabled 1
  -trace_components INSTRUCTION_ISSUE
  -trace_sampling_core 0
  ```

  The bundled `configs/SM120_RTX5090/gpgpusim.config:274-276` ships with
  `-trace_enabled 0`, `-trace_components LIVENESS` and `-trace_sampling_core -1`.
- **One SM: yes.** `-trace_sampling_core N` traces only SM N, and `-1` traces all SMs
  (`SHADER_DTRACE`, `shader_trace.h:39-41`).
- **Cycle range: no.** The only trace options are `-trace_enabled`, `-trace_components`,
  `-trace_sampling_core` and `-trace_sampling_memory_partition`. A cycle window has to be
  cut from the log afterwards, or added as a source change.

## 2. Build and vector-add runs

Triton GEMM was skipped as instructed. At one point the user asked to stop, believing the
build had failed. It had not, and the untraced run had already finished. The user then
asked for the traced run, which was done afterwards.

### Environment

macOS arm64 host has no CUDA, so the simulator was built in an arm64 Linux container
(OrbStack Docker, 15 CPUs, 15.7 GiB). The image is the repo's `docker/Dockerfile.ci`
truncated after its apt layer (`env/Dockerfile.slim`), which skips GoogleTest and the
Python/Triton/Torch stack. Toolchain: CUDA 12.8 (nvcc V12.8.61), GCC 11.4.0, aarch64.

```bash
orbctl start
cd ~/Personal/Courses/ENGG5101/proj/FlashGPU-Sim
docker build -f ../env/Dockerfile.slim -t flashgpu-sim-slim:local .
```

### Build: succeeded

```bash
docker run --rm -v "$PWD:/gpgpu-sim" -w /gpgpu-sim flashgpu-sim-slim:local \
  bash -c 'export CUDA_INSTALL_PATH=/usr/local/cuda; source setup_environment; time make -j15'
```

Exit 0, 27.7 s wall. Libraries are in `FlashGPU-Sim/lib/gcc-11.4.0/cuda-12080/release/`.
Log: `notes/logs/sim_build.log`. The build string `..._modified_0` means 0 changed files.

### Runs

```bash
cd ~/Personal/Courses/ENGG5101/proj
for mode in notrace trace; do
  LIMIT_SECONDS=1800 docker run --rm -e LIMIT_SECONDS \
    -v "$PWD/FlashGPU-Sim:/gpgpu-sim" -v "$PWD:/proj" -w /gpgpu-sim \
    flashgpu-sim-slim:local bash /proj/scripts/run_vectoradd_pilot.sh $mode
done
scripts/count_issue_events.sh FlashGPU-Sim/tutorials/vectorAdd/run/trace/simulation.log 0
```

(The untraced run used `LIMIT_SECONDS=1200`; neither run came close to the limit.)

`scripts/run_vectoradd_pilot.sh` follows `tutorials/vectorAdd/run.sh` (copies
`configs/SM120_RTX5090`, builds with `-cudart shared`, checks the `libcudart` link), but
writes into `tutorials/vectorAdd/run/<mode>/` and times only the simulated binary.
`OMP_NUM_THREADS=8`. The `trace` mode edits only the copied `gpgpusim.config`:
`-trace_enabled 1`, `-trace_components INSTRUCTION_ISSUE`, `-trace_sampling_core 0`.

Workload: 2,000,000 elements, 7,813 CTAs × 256 threads, on 170 SMs
(`-gpgpu_n_clusters 170`, 1 core per cluster).

| Metric | No tracing | INSTRUCTION_ISSUE, SM 0 |
| --- | ---: | ---: |
| Result | `Test PASSED` | `Test PASSED` |
| Wall-clock, simulation only | 55.9 s | 59.0 s |
| CPU user / sys | 255.1 s / 3.6 s | 267.8 s / 5.1 s |
| `gpu_tot_sim_cycle` | 31,874 | 31,874 |
| `gpu_tot_sim_insn` | 44,001,408 | 44,001,408 |
| `simulation.log` size | 166,523 B | 150,591,263 B (150.6 MB) |
| INSTRUCTION_ISSUE lines / bytes | 0 | 688,480 / 150,424,752 B |

- Tracing did not change the simulated result: cycle and instruction counts are identical.
- The wall-clock difference (+3.1 s, +5.6%) comes from one run each, so the noise is
  unknown.
- The trace averages about 218 bytes per record. Most of each line is the PTX text after `|`.
- All trace lines are from Core 0, which confirms that `-trace_sampling_core 0` works.

### Per-event counts, SM 0

SM 0 records span cycles 6,657–29,971, on 4 schedulers and 48 distinct warp slots.

| Event | Count |
| --- | ---: |
| `STALL_SCOREBOARD` | 654,915 |
| `STALL_READY_NO_ISSUE` | 25,101 |
| `ISSUE` | 8,464 |
| Total | 688,480 |

`STALL_SCOREBOARD` by `prod`: `MEM_GLOBAL` 623,503 · `OTHER` 24,676 · `SP_INT` 6,736.
`ISSUE` by `op`: `LD` 2,208 · `INT` 2,208 · `ALU` 2,208 · `SP` 736 · `OTHER` 736 · `ST` 368.

Checks and interpretation:

- **`ISSUE` count matches the executed instructions.** 368 stores means 368 warps on SM 0.
  368 warps × 23 instructions = 8,464, which equals the `ISSUE` count. The run total is
  `gpgpu_n_tot_w_icount` = 1,437,544 warp instructions, about 8,456 per SM on average.
- **Stall records are not stall cycles.** A warp blocked on a load is recorded again on
  every scheduler pass that reaches it. 623,503 `MEM_GLOBAL` records over ~23k active
  cycles × 4 schedulers is several records per scheduler-cycle. Most of them
  (624,208 `STALL_SCOREBOARD op=SP`) are the `add.f32` waiting on its two global loads.
- **All 24,676 `STALL_SCOREBOARD prod=OTHER` records are not scoreboard stalls.** Each
  one has a `STALL_READY_NO_ISSUE` record for the same cycle, scheduler and warp. That
  record is emitted only when `checkCollision` is false. §3 shows that every one of
  these pairs comes from the MIO issue gate. The remaining 425 `STALL_READY_NO_ISSUE`
  records stand alone. Raw example:

  ```text
  GPGPU-Sim Cycle 6662: INSTRUCTION_ISSUE - Core 0 - Scheduler 1 - warp=21 dyn=21 event=STALL_SCOREBOARD op=LD pc=0x0 prod=OTHER |  PC=0x000 (sass_ptxline/module-ZKDrlW/guide.input.ptx:28) ld.param.u64 %rd1, [_Z9vectorAddPKfS0_Pfi_param_0];
  GPGPU-Sim Cycle 6662: INSTRUCTION_ISSUE - Core 0 - Scheduler 1 - warp=21 dyn=21 event=STALL_READY_NO_ISSUE op=LD pc=0x0 prod=- |  PC=0x000 (sass_ptxline/module-ZKDrlW/guide.input.ptx:28) ld.param.u64 %rd1, [_Z9vectorAddPKfS0_Pfi_param_0];
  ```

  Real scoreboard-collision records therefore number 654,915 − 24,676 = 630,239.

Raw `ISSUE` example (first record):

```text
GPGPU-Sim Cycle 6657: INSTRUCTION_ISSUE - Core 0 - Scheduler 1 - warp=1 dyn=1 event=ISSUE op=LD pc=0x0 prod=- |  PC=0x000 (sass_ptxline/module-ZKDrlW/guide.input.ptx:28) ld.param.u64 %rd1, [_Z9vectorAddPKfS0_Pfi_param_0];
```

### Output locations

- Untraced log: `FlashGPU-Sim/tutorials/vectorAdd/run/notrace/simulation.log`
- Traced log (150.6 MB): `FlashGPU-Sim/tutorials/vectorAdd/run/trace/simulation.log`
- MIO-ablation traced log (149.9 MB, §3):
  `FlashGPU-Sim/tutorials/vectorAdd/run/trace_nomio/simulation.log`
- `run/` is git-ignored by the simulator repo. Console output and the build log are in
  `notes/logs/`.

## 3. What causes the `prod=OTHER` + `STALL_READY_NO_ISSUE` pairs

Question: in §2, every `STALL_SCOREBOARD prod=OTHER` record was paired with a
`STALL_READY_NO_ISSUE` record for the same warp. Is that really because the shared-memory
or MIO readiness checks failed? The pairing was shown in the data, but the cause had only
been inferred from the code. It is now checked in two ways: from the branch structure,
and with an ablation run.

### Branch structure (`src/gpgpu-sim/shader.cc:2453-2469`, `2758-2797`)

With `max_insn_issue_per_warp 1`, each warp gets at most one pass of the inner `while`
loop per scheduler per cycle. `shader_core_ctx::issue()` calls each scheduler's `cycle()`
once per core cycle (`shader.cc:2116-2120`). So a (cycle, scheduler, warp) key
identifies exactly one pass. For an instruction whose PC matches the SIMT stack, that
pass first evaluates (`shader.cc:2465-2469`):

```text
A = !checkCollision(warp, pI)
B = pI->op != BARRIER_OP || named_barrier_issue_ready(warp)
C = shared_load_issue_ready    = !shared_load_recurrence_applies(pI)  || !mask.any() || warp.shared_load_issue_ready(now)
D = shared_store_issue_ready   = !shared_store_recurrence_applies(pI) || !mask.any() || warp.shared_store_issue_ready(now)
E = mio_issue_ready            = !mio_service_applies(pI)             || !mask.any() || shader.mio_issue_ready(now)
```

- **`STALL_SCOREBOARD`** is emitted when `!(A && B && C && D && E)`, in the `else` branch at
  `shader.cc:2758-2765`. The `prod` value is `getCollisionType()`, which starts from
  `PROD_OTHER` and only changes on a real collision (`scoreboard.cc:232-255`).
- **`STALL_READY_NO_ISSUE`** is emitted when the instruction did not issue, it is current,
  and A and B are evaluated again and are both true (`shader.cc:2792-2797`).
- Between the two evaluations the `else` branch only prints. `checkCollision`,
  `getCollisionType` and `named_barrier_issue_ready` are all `const`
  (`scoreboard.cc:264`, `scoreboard.cc:232`, `shader.cc:6194`), so A and B have the same
  value both times.

Therefore a pair means A and B are true and at least one of C, D, E is false. In other
words, it is always a shared-load, shared-store or MIO gate stall and never a scoreboard
collision. A real collision makes A false and suppresses `STALL_READY_NO_ISSUE`. A
named-barrier block makes B false: it gives a lone `STALL_SCOREBOARD prod=OTHER` and no
pair.

### Which of C, D, E it is in vector-add

- **C and D are ruled out.** `shared_load_recurrence_applies` and
  `shared_store_recurrence_applies` (`shader.cc:96-106`) require an ordinary `LOAD_OP` or
  `STORE_OP` in `shared_space` (`is_ordinary_shared_load` and `is_ordinary_shared_store`,
  `shader.cc:64-72`). The kernel PTX (`run/trace/vectorAdd.1.sm_120a.ptx`) has no
  `.shared` instructions (0 matches). Its only memory instructions are 4× `ld.param`,
  2× `ld.global` and 1× `st.global`. So C and D are always true here, even though the
  config enables the recurrences (`-gpgpu_shmem_load_issue_interval 4`,
  `-gpgpu_shmem_store_issue_interval 4`).
- **E fits.** `mio_service_applies` is `gpgpu_mio_issue_interval != 0 &&
  is_mio_instruction(pI)` (`shader.cc:108-111`). The config sets
  `-gpgpu_mio_issue_interval 2` and `-gpgpu_mio_issue_queue_depth 16`. `LOAD_OP` and
  `STORE_OP` are MIO instructions (`shader.cc:74-92`). `mio_issue_ready` returns false
  while the SM-wide service queue holds 16 pending entries
  (`flash/issue_interval_timing.h`, `issue_service_queue_timing_t::ready`).
- **The paired records fall only on MIO instructions.** All 24,676 pairs, broken down by
  instruction from the §2 trace:

  | Instruction | Pairs |
  | --- | ---: |
  | `ld.param.u64 %rd3` (param_2) | 6,139 |
  | `ld.param.u64 %rd2` (param_1) | 5,713 |
  | `ld.param.u32 %r2` (param_3) | 5,130 |
  | `ld.param.u64 %rd1` (param_0) | 3,971 |
  | `ld.global.f32 %f1` | 2,196 |
  | `ld.global.f32 %f2` | 1,157 |
  | `st.global.f32` | 370 |
  | Non-memory instructions | 0 |

  The 425 unpaired `STALL_READY_NO_ISSUE` records fall on ALU/INT/branch instructions
  plus 8 `ld.global`. Those are cases where the instruction was ready but had no free
  execution-unit slot.

### Ablation: MIO gate disabled

The same traced run was repeated with only `-gpgpu_mio_issue_interval 0` changed in the
copied config. This makes `mio_service_applies` false, so E is always true.

```bash
cd ~/Personal/Courses/ENGG5101/proj
LIMIT_SECONDS=1800 docker run --rm -e LIMIT_SECONDS \
  -v "$PWD/FlashGPU-Sim:/gpgpu-sim" -v "$PWD:/proj" -w /gpgpu-sim \
  flashgpu-sim-slim:local bash /proj/scripts/run_vectoradd_pilot.sh trace_nomio
scripts/count_issue_events.sh FlashGPU-Sim/tutorials/vectorAdd/run/trace_nomio/simulation.log 0
```

| SM 0 | MIO interval 2 (default) | MIO interval 0 |
| --- | ---: | ---: |
| `STALL_SCOREBOARD prod=OTHER` | 24,676 | **0** |
| `prod=OTHER` / `READY_NO_ISSUE` pairs | 24,676 | **0** |
| `STALL_SCOREBOARD` total | 654,915 | 667,796 |
| `STALL_READY_NO_ISSUE` | 25,101 | 13,255 |
| `ISSUE` | 8,464 | 8,464 |
| `gpu_tot_sim_cycle` | 31,874 | 32,257 |
| Result | `Test PASSED` | `Test PASSED` |

Disabling only the MIO gate removes every `prod=OTHER` record and every pair. Since C
and D cannot be false for this kernel, **in vector-add all 24,676 pairs come from
`mio_issue_ready` being false** (the SM-wide MIO service queue is full).

Notes:

- The ablation changes timing (+383 cycles, +1.2%). The other counts move too, so it is
  only a causal check of where `prod=OTHER` comes from, not a comparable baseline.
- The trace alone cannot tell C, D and E apart. In a kernel that uses shared memory (for
  example the Triton GEMM), a pair could also come from the shared-load or shared-store
  recurrence, and the same ablation would be needed with the
  `-gpgpu_shmem_*_issue_interval` options. A viewer should label these pairs as "issue
  gate (MIO/shared)" and not as a scoreboard stall.
