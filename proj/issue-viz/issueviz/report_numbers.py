#!/usr/bin/env python3
"""Print the numbers and LaTeX table rows used in the report from analyze.py output.

usage: report_numbers.py results.json results_mio0.json va.json gemm.json
"""
import json
import sys

import numpy as np

import analyze as A

ROWS = [(('SB_MemGlobal',), 'Dep.: global memory'), (('SB_MemShared',), 'Dep.: shared memory'),
        (('SB_TensorCore',), 'Dep.: tensor core'),
        (('SB_SpInt', 'SB_Sfu', 'SB_Tma', 'SB_Other'), 'Dep.: ALU, SFU'),
        (('Barrier', 'Membar'), 'Barrier'), (('WaitTMA', 'WaitWGMMA', 'WaitTCGen05', 'Atomic'), 'TMA wait'),
        (('MioThrottle',), 'MIO throttle / TMA hold'), (('Drain',), 'Drain'),
        (('NoInstruction',), 'Instruction fetch'), (('Selected',), 'Issued'),
        ('_other', 'Other')]
LISTED = [k for keys, _ in ROWS if keys != '_other' for k in keys]


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def fmt_pct(x):
    if x == 0:
        return '0'
    if x < 0.1:
        return '$<$0.1'
    return '%.1f' % x


def drain_stats(path):
    d, first, span, cyc, dense = A.load(path)
    R = d['reasons']
    dr = R.index('Drain')
    lens, gaps = [], []
    for w, r in d['runs'].items():
        runs = [(r[i], r[i + 1], r[i + 2]) for i in range(0, len(r), 3)]
        for j, (s, ln, c) in enumerate(runs):
            if c == dr:
                lens.append(ln)
                # gap until the slot is reused (next run start)
                if j + 1 < len(runs):
                    gaps.append(runs[j + 1][0] - (s + ln))
    return (float(np.mean(lens)) if lens else 0, float(np.median(lens)) if lens else 0,
            float(np.mean(gaps)) if gaps else 0, len(lens))


def main():
    res = json.load(open(sys.argv[1]))
    mio = json.load(open(sys.argv[2]))
    va_json, gemm_json = sys.argv[3], sys.argv[4]
    va, gm = res
    print('% coverage rows')
    for key, label in ROWS:
        cells = [label]
        for r in (va, gm):
            cov = r['coverage']
            tot = r['coverage_total']['warp_cycles']
            if key == '_other':
                names = [k for k in cov if k not in LISTED]
            else:
                names = [k for k in key if k in cov]
            n = sum(cov[k]['warp_cycles'] for k in names)
            c = sum(cov[k]['covered'] for k in names)
            cells += [fmt_pct(pct(n, tot)) + '\\%', (fmt_pct(pct(c, n)) + '\\%') if n else '--']
        print(' & '.join(cells) + ' \\\\')
    for r in (va, gm):
        t = r['coverage_total']
        print('%s: coverage %.1f%%' % (r['name'], pct(t['covered'], t['warp_cycles'])))
    print('% validation')
    for r in (va, gm):
        print(r['name'], r['validation'])
    print('% low-issue windows')
    for r in (va, gm):
        W = r['windows']
        sa, sl = W['states_all'], W['states_low']
        print(r['name'], 'zero-issue %d/%d, low=%d (thr %d), resident low %.1f all %.1f' % (
            W['n_zero_issue'], W['n_active'], W['n_low'], W['low_threshold'], W['resident_low_mean'], W['resident_all_mean']))
        print('  all:', {k: round(pct(v, sa['total']), 1) for k, v in sorted(sa['reasons'].items(), key=lambda x: -x[1])})
        print('  low:', {k: round(pct(v, sl['total']), 1) for k, v in sorted(sl['reasons'].items(), key=lambda x: -x[1])})
        print('  groups all:', {k: round(pct(v, sa['total']), 1) for k, v in sa['groups'].items()})
        print('  groups low:', {k: round(pct(v, sl['total']), 1) for k, v in sl['groups'].items()})
        print('  events low:', W['events_low']['labels'])
        print('  events all:', W['events_all']['labels'])
    print('% cross-tab')
    for r in (va, gm):
        for k, x in r['crosstab'].items():
            t = sum(x.values())
            print(' ', r['name'], k, t, {kk: round(pct(n, t), 1) for kk, n in sorted(x.items(), key=lambda kv: -kv[1])[:3]})
    print('% MIO interval 0')
    for r0, r1 in zip(res, mio):
        e0 = {k: sum(v.values()) for k, v in r0['crosstab'].items()}
        e1 = {k: sum(v.values()) for k, v in r1['crosstab'].items()}
        print(r0['name'], 'cycles', r0['meta']['stats'].get('gpu_tot_sim_cycle'), '->', r1['meta']['stats'].get('gpu_tot_sim_cycle'),
              'SB/OTHER', e0.get('SB/OTHER', 0), '->', e1.get('SB/OTHER', 0),
              'READY_NO_ISSUE', e0.get('READY_NO_ISSUE', 0), '->', e1.get('READY_NO_ISSUE', 0),
              'MioThrottle wc', r0['coverage'].get('MioThrottle', {}).get('warp_cycles', 0), '->',
              r1['coverage'].get('MioThrottle', {}).get('warp_cycles', 0))
    print('% drain stats (mean len, median len, mean gap to reuse, n)')
    print('vectorAdd', drain_stats(va_json))
    print('GEMM', drain_stats(gemm_json))


if __name__ == '__main__':
    main()
