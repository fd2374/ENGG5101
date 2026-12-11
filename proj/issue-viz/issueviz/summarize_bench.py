#!/usr/bin/env python3
"""Summarize bench.sh results: wall time (mean, s.d.) and log size per workload/config."""
import re
import statistics as st
import sys
from collections import defaultdict

CFG_NAME = {'none': 'none (baseline)', 'INSTRUCTION_ISSUE': 'INSTRUCTION_ISSUE',
            'WARP_STATE': 'WARP_STATE', 'INSTRUCTION_ISSUE,WARP_STATE': 'both'}


def main(path):
    runs = defaultdict(list)
    sizes = {}
    for line in open(path):
        kv = dict(re.findall(r'(\w+)=(\S*)', line))
        if 'workload' not in kv:
            continue
        key = (kv['workload'], kv['components'])
        runs[key].append(float(kv['wall_s']))
        sizes[key] = int(kv['log_bytes'])
    out = {}
    for (wl, cfg), ts in runs.items():
        out[(wl, cfg)] = (st.mean(ts), st.stdev(ts) if len(ts) > 1 else 0.0, sizes[(wl, cfg)] / 1e6, len(ts))
    base = {wl: out[(wl, 'none')] for wl in ('vectoradd', 'gemm') if (wl, 'none') in out}
    print('%-30s %22s %22s' % ('config', 'vectorAdd wall/log', 'GEMM wall/log'))
    for cfg in CFG_NAME:
        cells = []
        for wl in ('vectoradd', 'gemm'):
            if (wl, cfg) in out:
                m, s, mb, n = out[(wl, cfg)]
                ov = 100 * (m / base[wl][0] - 1) if wl in base else 0
                cells.append('%.1f+-%.1f (%+.1f%%) %.1fMB' % (m, s, ov, mb))
            else:
                cells.append('-')
        print('%-30s %s' % (cfg, '  '.join(cells)))
    print('\n% LaTeX rows')
    for cfg, name in CFG_NAME.items():
        row = ['\\cc{%s}' % name.replace('_', '\\_') if cfg != 'none' else 'none (baseline)']
        for wl in ('vectoradd', 'gemm'):
            m, s, mb, n = out[(wl, cfg)]
            row.append('%.1f $\\pm$ %.1f' % (m, s))
            row.append('%.1f' % mb)
        print(' & '.join(row) + ' \\\\')


if __name__ == '__main__':
    main(sys.argv[1])
