#!/usr/bin/env python3
"""Parse FlashGPU-Sim INSTRUCTION_ISSUE / WARP_STATE traces into compact JSON.

The simulator writes trace records into its stdout log. This parser streams the
log once, keeps only the records of one SM inside an optional cycle range, and
emits a columnar JSON document that the viewer and the analysis scripts read.

Record formats (see FlashGPU-Sim docs/tracing.md):
  GPGPU-Sim Cycle C: INSTRUCTION_ISSUE - Core K - Scheduler S - warp=W dyn=D
      event=E op=O pc=0xP prod=R | <instruction text>
  GPGPU-Sim Cycle C: WARP_STATE - Core K - Scheduler S - iss=0|1 ws=W:c,W:c,...
"""
import argparse
import json
import os
import re
import sys
import time

ISSUE_RE = re.compile(
    r'^GPGPU-Sim Cycle (\d+): INSTRUCTION_ISSUE - Core (\d+) - Scheduler (\d+) - '
    r'warp=(\d+) dyn=(\d+) event=(\w+) op=(\w+) pc=(0x[0-9a-fA-F]+) prod=(\S+) \| ?(.*)$')
STATE_RE = re.compile(
    r'^GPGPU-Sim Cycle (\d+): WARP_STATE - Core (\d+) - Scheduler (\d+) - iss=(\d) ws=(\S*)')
STAT_RE = re.compile(r'^(gpu_sim_cycle|gpu_sim_insn|gpu_tot_sim_cycle|gpu_tot_sim_insn|'
                     r'gpgpu_n_tot_w_icount|gpgpu_n_tot_thrd_icount) = (\d+)')
PERSM_RE = re.compile(r'^gpgpu_w_icount_per_sm =(.*)$')

EVENTS = ['ISSUE', 'STALL_SCOREBOARD', 'STALL_READY_NO_ISSUE']
# warp_stall_reason_t order in src/gpgpu-sim/shader.h (codes are base-36 digits)
REASONS = ['Selected', 'NoInstruction', 'Barrier', 'Membar', 'WaitTMA', 'WaitWGMMA',
           'WaitTCGen05', 'Atomic', 'SB_MemGlobal', 'SB_MemShared', 'SB_TensorCore',
           'SB_SpInt', 'SB_Sfu', 'SB_Tma', 'SB_Other', 'MathPipeThrottle',
           'MioThrottle', 'PipeStallOther', 'NotSelected', 'Drain']
# base-36 codes index warp_stall_reason_t; 'z' is the trace-only "Drain" state
# (functionally finished warp still holding its slot for outstanding stores).
CODE = {c: i for i, c in enumerate('0123456789abcdefghijklmnopqrstuvwxy')}
CODE['z'] = REASONS.index('Drain')


def parse(path, core=0, lo=None, hi=None, keep_text=True):
    t0 = time.time()
    pcs = {}            # pc -> index
    pc_list = []        # [pc, op, text]
    prods = {}
    prod_list = []
    ev = {'c': [], 'w': [], 's': [], 'e': [], 'p': [], 'r': [], 'd': []}
    # WARP_STATE: per warp run-length encoding [start, len, code]
    runs = {}
    cur = {}            # warp -> [start, last_cycle, code]
    warp_sched = {}
    sched_iss = {}      # cycle -> issued-scheduler count from WARP_STATE
    state_records = 0
    state_cycles = set()
    stats = {}
    per_sm = None
    stall_breakdown = {}
    in_breakdown = False
    n_lines = 0
    n_issue_all = 0
    n_state_all = 0
    first_cycle = last_cycle = None

    def close_run(w):
        st, last, code = cur.pop(w)
        runs.setdefault(w, []).extend([st, last - st + 1, code])

    with open(path, 'r', errors='replace') as f:
        for line in f:
            n_lines += 1
            if line.startswith('GPGPU-Sim Cycle'):
                if 'INSTRUCTION_ISSUE - Core' in line:
                    m = ISSUE_RE.match(line)
                    if not m:
                        continue
                    n_issue_all += 1
                    cyc = int(m.group(1))
                    if int(m.group(2)) != core:
                        continue
                    if (lo is not None and cyc < lo) or (hi is not None and cyc > hi):
                        continue
                    pc = int(m.group(8), 16)
                    if pc not in pcs:
                        pcs[pc] = len(pc_list)
                        text = m.group(10).strip() if keep_text else ''
                        # drop the redundant "PC=0x.. (file:line)" prefix but keep the line no.
                        mm = re.match(r'PC=0x[0-9a-fA-F]+ \(([^)]*)\) ?(.*)$', text)
                        if mm:
                            src = mm.group(1).rsplit('/', 1)[-1]
                            text = '%s  [%s]' % (mm.group(2), src)
                        pc_list.append([pc, m.group(7), text])
                    prod = m.group(9)
                    if prod not in prods:
                        prods[prod] = len(prod_list)
                        prod_list.append(prod)
                    ev['c'].append(cyc)
                    ev['w'].append(int(m.group(4)))
                    ev['s'].append(int(m.group(3)))
                    ev['e'].append(EVENTS.index(m.group(6)))
                    ev['p'].append(pcs[pc])
                    ev['r'].append(prods[prod])
                    ev['d'].append(int(m.group(5)))
                    warp_sched[int(m.group(4))] = int(m.group(3))
                    first_cycle = cyc if first_cycle is None else min(first_cycle, cyc)
                    last_cycle = cyc if last_cycle is None else max(last_cycle, cyc)
                elif 'WARP_STATE - Core' in line:
                    m = STATE_RE.match(line)
                    if not m:
                        continue
                    n_state_all += 1
                    cyc = int(m.group(1))
                    if int(m.group(2)) != core:
                        continue
                    if (lo is not None and cyc < lo) or (hi is not None and cyc > hi):
                        continue
                    sch = int(m.group(3))
                    state_records += 1
                    state_cycles.add(cyc)
                    if m.group(4) == '1':
                        sched_iss[cyc] = sched_iss.get(cyc, 0) + 1
                    for item in m.group(5).split(','):
                        if not item:
                            continue
                        w, c = item.split(':')
                        w = int(w)
                        code = CODE[c]
                        warp_sched[w] = sch
                        r = cur.get(w)
                        if r is not None and r[2] == code and r[1] == cyc - 1:
                            r[1] = cyc
                        else:
                            if r is not None:
                                close_run(w)
                            cur[w] = [cyc, cyc, code]
                    first_cycle = cyc if first_cycle is None else min(first_cycle, cyc)
                    last_cycle = cyc if last_cycle is None else max(last_cycle, cyc)
                continue
            m = STAT_RE.match(line)
            if m:
                stats[m.group(1)] = int(m.group(2))
                continue
            m = PERSM_RE.match(line)
            if m:
                per_sm = [int(x) for x in m.group(1).split()]
                continue
            if line.startswith('Warp Stall Breakdown'):
                in_breakdown = True
                continue
            if in_breakdown:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in REASONS:
                    stall_breakdown[parts[0]] = stall_breakdown.get(parts[0], 0) + int(parts[1])
                    continue
                in_breakdown = False
    for w in list(cur):
        close_run(w)

    parse_s = time.time() - t0
    meta = {
        'log': os.path.abspath(path),
        'log_bytes': os.path.getsize(path),
        'log_lines': n_lines,
        'core': core,
        'cycle_lo': lo if lo is not None else first_cycle,
        'cycle_hi': hi if hi is not None else last_cycle,
        'first_cycle': first_cycle,
        'last_cycle': last_cycle,
        'issue_records_all_cores': n_issue_all,
        'state_records_all_cores': n_state_all,
        'issue_records': len(ev['c']),
        'state_records': state_records,
        'state_cycles': len(state_cycles),
        'parse_seconds': round(parse_s, 3),
        'stats': stats,
        'w_icount_this_sm': (per_sm[core] if per_sm and core < len(per_sm) else None),
        'stall_breakdown_all_sms': stall_breakdown,
    }
    # delta-encode cycles for compactness
    c = ev['c']
    if c:
        order = sorted(range(len(c)), key=lambda i: (c[i], ev['s'][i]))
        for k in ev:
            ev[k] = [ev[k][i] for i in order]
        c = ev['c']
        ev['c'] = [c[0]] + [c[i] - c[i - 1] for i in range(1, len(c))]
    return {
        'meta': meta,
        'events_labels': EVENTS,
        'reasons': REASONS,
        'prods': prod_list,
        'pcs': pc_list,
        'events': ev,
        'warp_sched': {str(k): v for k, v in sorted(warp_sched.items())},
        'runs': {str(k): v for k, v in sorted(runs.items())},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('log')
    ap.add_argument('-o', '--out', required=True, help='output JSON path')
    ap.add_argument('--core', type=int, default=0)
    ap.add_argument('--cycles', default=None, help='LO:HI inclusive cycle range')
    ap.add_argument('--name', default=None, help='workload label stored in meta')
    ap.add_argument('--no-text', action='store_true', help='drop instruction text')
    a = ap.parse_args(argv)
    lo = hi = None
    if a.cycles:
        s_lo, s_hi = a.cycles.split(':')
        lo = int(s_lo) if s_lo else None
        hi = int(s_hi) if s_hi else None
    doc = parse(a.log, a.core, lo, hi, keep_text=not a.no_text)
    doc['meta']['name'] = a.name or os.path.basename(os.path.dirname(os.path.abspath(a.log)))
    with open(a.out, 'w') as f:
        json.dump(doc, f, separators=(',', ':'))
    m = doc['meta']
    print('%s: %d issue records, %d state records, cycles %s..%s, parse %.1fs, json %.2f MB' % (
        m['name'], m['issue_records'], m['state_records'], m['first_cycle'], m['last_cycle'],
        m['parse_seconds'], os.path.getsize(a.out) / 1e6), file=sys.stderr)


if __name__ == '__main__':
    main()
