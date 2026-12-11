#!/usr/bin/env python3
"""Stream an all-SM trace (stdin) and check it against the simulator's own counters.

Checks
  1. per SM: ISSUE records == committed warp instructions (gpgpu_w_icount_per_sm)
  2. all SMs: WARP_STATE warp-cycles per reason == "Warp Stall Breakdown" totals
     (the trace-only Drain code 'z' is folded back into NoInstruction)
Nothing is written to disk except the JSON summary on stdout.
"""
import json
import sys
from collections import Counter

REASONS = ['Selected', 'NoInstruction', 'Barrier', 'Membar', 'WaitTMA', 'WaitWGMMA',
           'WaitTCGen05', 'Atomic', 'SB_MemGlobal', 'SB_MemShared', 'SB_TensorCore',
           'SB_SpInt', 'SB_Sfu', 'SB_Tma', 'SB_Other', 'MathPipeThrottle',
           'MioThrottle', 'PipeStallOther', 'NotSelected']
CH = '0123456789abcdefghijklmnopqrstuvwxyz'


def main():
    issue = Counter()
    stall = Counter()
    codes = Counter()
    per_sm = None
    breakdown = {}
    in_bd = False
    lines = 0
    for line in sys.stdin:
        lines += 1
        if line.startswith('GPGPU-Sim Cycle'):
            k = line.find(' - Core ')
            if k < 0:
                continue
            if 'INSTRUCTION_ISSUE' in line[:k + 1]:
                j = line.find(' ', k + 8)
                core = int(line[k + 8:j])
                if 'event=ISSUE ' in line:
                    issue[core] += 1
                else:
                    stall[core] += 1
            elif 'WARP_STATE' in line[:k + 1]:
                ws = line[line.find('ws=') + 3:].rstrip()
                for part in ws.split(','):
                    if part:
                        codes[part[-1]] += 1
            continue
        if line.startswith('gpgpu_w_icount_per_sm ='):
            per_sm = [int(x) for x in line.split('=', 1)[1].split()]
        elif line.startswith('Warp Stall Breakdown'):
            in_bd = True
        elif in_bd:
            p = line.split()
            if len(p) >= 2 and p[0] in REASONS:
                breakdown[p[0]] = int(p[1])
            else:
                in_bd = False
    ws_tot = Counter()
    for c, n in codes.items():
        name = 'NoInstruction' if c == 'z' else REASONS[CH.index(c)]
        ws_tot[name] += n
    res = {'lines': lines, 'issue_total': sum(issue.values()), 'stall_total': sum(stall.values()),
           'drain_warp_cycles': codes.get('z', 0)}
    if per_sm is not None:
        mism = [i for i, n in enumerate(per_sm) if issue.get(i, 0) != n]
        res['per_sm'] = {'n_sms': len(per_sm), 'sms_with_issue': len(issue), 'mismatches': mism[:20],
                         'n_mismatch': len(mism), 'w_icount_total': sum(per_sm)}
    if breakdown:
        diff = {r: (ws_tot.get(r, 0), breakdown.get(r, 0)) for r in REASONS
                if ws_tot.get(r, 0) != breakdown.get(r, 0)}
        res['warp_state'] = {'trace_total': sum(ws_tot.values()), 'stats_total': sum(breakdown.values()),
                             'reasons_mismatched': diff}
    json.dump(res, sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
