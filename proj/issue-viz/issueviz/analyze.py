#!/usr/bin/env python3
"""Quantitative analysis of a parsed trace (parse_trace.py JSON).

Reports, for one SM:
  * validation: ISSUE records vs committed warp instructions, vs Selected warp-cycles
  * stall composition of the lowest-issue fixed-length windows vs the whole run,
    measured both as INSTRUCTION_ISSUE stall records and as WARP_STATE warp-cycles
  * coverage: share of warp-cycles in each WARP_STATE class that carry at least
    one INSTRUCTION_ISSUE record (what the issue trace can observe)
  * cross-tab: INSTRUCTION_ISSUE event/producer vs the WARP_STATE class of the
    same warp in the same cycle (what each record actually means)
"""
import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

GROUPS = ['Dependency', 'Drain', 'Barrier/async wait', 'Other', 'Issued']
R2G = {
    'Selected': 4, 'NotSelected': 3, 'MathPipeThrottle': 3, 'MioThrottle': 3, 'PipeStallOther': 3,
    'NoInstruction': 3, 'Drain': 1, 'Barrier': 2, 'Membar': 2, 'WaitTMA': 2, 'WaitWGMMA': 2,
    'WaitTCGen05': 2, 'Atomic': 2, 'SB_MemGlobal': 0, 'SB_MemShared': 0, 'SB_TensorCore': 0,
    'SB_SpInt': 0, 'SB_Sfu': 0, 'SB_Tma': 0, 'SB_Other': 0,
}


def load(path):
    with open(path) as f:
        d = json.load(f)
    m = d['meta']
    first, last = m['first_cycle'], m['last_cycle']
    span = last - first + 1
    ev = d['events']
    cyc = np.cumsum(np.asarray(ev['c'], dtype=np.int64)) if ev['c'] else np.zeros(0, np.int64)
    warps = sorted(int(w) for w in d['warp_sched'])
    nW = max(warps) + 1 if warps else 0
    dense = np.full((nW, span), -1, dtype=np.int16)
    for w, r in d['runs'].items():
        w = int(w)
        for i in range(0, len(r), 3):
            dense[w, r[i] - first:r[i] - first + r[i + 1]] = r[i + 2]
    return d, first, span, cyc, dense


def label_event(d, e, r):
    name = d['events_labels'][e]
    if name == 'STALL_SCOREBOARD':
        return 'SB/' + d['prods'][r]
    return {'ISSUE': 'ISSUE', 'STALL_READY_NO_ISSUE': 'READY_NO_ISSUE'}[name]


def analyze(path, window=100, low_frac=0.10):
    d, first, span, cyc, dense = load(path)
    R = d['reasons']
    ev = d['events']
    e = np.asarray(ev['e']); w = np.asarray(ev['w']); r = np.asarray(ev['r'])
    rel = cyc - first
    out = {'name': d['meta'].get('name'), 'meta': d['meta']}
    has_state = (dense >= 0).any()

    # ---- validation ----
    n_issue = int((e == 0).sum())
    sel = R.index('Selected')
    out['validation'] = {
        'issue_records': n_issue,
        'w_icount_this_sm': d['meta'].get('w_icount_this_sm'),
        'selected_warp_cycles': int((dense == sel).sum()) if has_state else None,
        'stall_records': int((e != 0).sum()),
        'state_warp_cycles': int((dense >= 0).sum()),
    }

    # ---- per-cycle series ----
    issues = np.bincount(rel[e == 0], minlength=span)[:span]
    resident = (dense >= 0).sum(axis=0)
    # ---- windows ----
    nwin = span // window
    win_issue = issues[:nwin * window].reshape(nwin, window).sum(axis=1)
    win_res = resident[:nwin * window].reshape(nwin, window).sum(axis=1)
    active = np.where(win_res > 0)[0]
    # low-issue windows: every active window at or below the low_frac quantile
    # of issue counts (ties included, so the selection is deterministic)
    thresh = np.quantile(win_issue[active], low_frac, method='lower') if len(active) else 0
    low = active[win_issue[active] <= thresh]
    k = len(low)
    low_mask = np.zeros(span, bool)
    for i in low:
        low_mask[i * window:(i + 1) * window] = True
    act_mask = np.zeros(span, bool)
    for i in active:
        act_mask[i * window:(i + 1) * window] = True

    def comp_states(mask):
        sub = dense[:, mask]
        cnt = Counter()
        vals, counts = np.unique(sub[sub >= 0], return_counts=True)
        for v, c in zip(vals, counts):
            cnt[R[v]] += int(c)
        tot = sum(cnt.values())
        groups = Counter()
        for k2, v in cnt.items():
            groups[GROUPS[R2G[k2]]] += v
        return {'total': tot, 'reasons': dict(cnt), 'groups': dict(groups)}

    def comp_events(mask):
        sel_ev = (e != 0) & mask[rel]
        cnt = Counter()
        for ee, rr in zip(e[sel_ev], r[sel_ev]):
            cnt[label_event(d, int(ee), int(rr))] += 1
        return {'total': int(sel_ev.sum()), 'labels': dict(cnt)}

    out['windows'] = {
        'window': window, 'n_windows': int(nwin), 'n_active': int(len(active)), 'n_low': int(k),
        'low_threshold': int(thresh), 'n_zero_issue': int((win_issue[active] == 0).sum()),
        'low_starts': [int(first + i * window) for i in low],
        'issue_per_window_all_mean': float(win_issue[active].mean()) if len(active) else 0.0,
        'issue_per_window_low_mean': float(win_issue[low].mean()) if len(low) else 0.0,
        'resident_low_mean': float(win_res[low].mean() / window) if len(low) else 0.0,
        'resident_all_mean': float(win_res[active].mean() / window) if len(active) else 0.0,
        'states_all': comp_states(act_mask), 'states_low': comp_states(low_mask),
        'events_all': comp_events(act_mask), 'events_low': comp_events(low_mask),
        'series_issue': win_issue.tolist(), 'series_resident': (win_res / window).round(2).tolist(),
    }

    # ---- coverage and cross-tab ----
    if has_state:
        covered = np.zeros_like(dense, dtype=bool)
        covered[w, rel] = True
        cov = {}
        for ri, name in enumerate(R):
            m = dense == ri
            n = int(m.sum())
            if n:
                cov[name] = {'warp_cycles': n, 'covered': int((covered & m).sum())}
        out['coverage'] = cov
        tot = int((dense >= 0).sum())
        out['coverage_total'] = {'warp_cycles': tot, 'covered': int((covered & (dense >= 0)).sum())}
        xt = defaultdict(Counter)
        st = dense[w, rel]
        for ee, rr, s in zip(e, r, st):
            xt[label_event(d, int(ee), int(rr))][R[s] if s >= 0 else 'not-resident'] += 1
        out['crosstab'] = {k2: dict(v) for k2, v in xt.items()}
    return out


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def report(res, fh=sys.stdout):
    p = lambda *a: print(*a, file=fh)
    v = res['validation']
    p('== %s' % res['name'])
    p('validation: ISSUE records %d, committed warp instructions %s, Selected warp-cycles %s' % (
        v['issue_records'], v['w_icount_this_sm'], v['selected_warp_cycles']))
    W = res['windows']
    p('windows: %d x %d cycles, %d with resident warps, %d zero-issue, low (<= %d issues): %d: issue/window %.1f (all %.1f), resident %.1f (all %.1f)' % (
        W['n_windows'], W['window'], W['n_active'], W['n_zero_issue'], W['low_threshold'], W['n_low'], W['issue_per_window_low_mean'],
        W['issue_per_window_all_mean'], W['resident_low_mean'], W['resident_all_mean']))
    for tag in ('all', 'low'):
        s = W['states_' + tag]
        p('  states %-3s ' % tag + ', '.join('%s %.1f%%' % (g, pct(s['groups'].get(g, 0), s['total'])) for g in GROUPS))
        p('             ' + ', '.join('%s %.1f%%' % (k, pct(n, s['total'])) for k, n in sorted(s['reasons'].items(), key=lambda x: -x[1])[:8]))
    for tag in ('all', 'low'):
        s = W['events_' + tag]
        p('  stall records %-3s (%d) ' % (tag, s['total']) + ', '.join('%s %.1f%%' % (k, pct(n, s['total'])) for k, n in sorted(s['labels'].items(), key=lambda x: -x[1])))
    if 'coverage' in res:
        c = res['coverage_total']
        p('coverage: %.1f%% of %d warp-cycles carry an INSTRUCTION_ISSUE record' % (pct(c['covered'], c['warp_cycles']), c['warp_cycles']))
        for k, x in sorted(res['coverage'].items(), key=lambda kv: -kv[1]['warp_cycles']):
            p('  %-16s %9d warp-cycles  covered %5.1f%%' % (k, x['warp_cycles'], pct(x['covered'], x['warp_cycles'])))
        p('cross-tab (record -> WARP_STATE of same warp/cycle):')
        for k, x in sorted(res['crosstab'].items(), key=lambda kv: -sum(kv[1].values())):
            t = sum(x.values())
            p('  %-18s %8d  ' % (k, t) + ', '.join('%s %.1f%%' % (kk, pct(n, t)) for kk, n in sorted(x.items(), key=lambda kv: -kv[1])[:4]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('json', nargs='+')
    ap.add_argument('--window', type=int, default=100)
    ap.add_argument('--low-frac', type=float, default=0.10)
    ap.add_argument('-o', '--out', default=None, help='write results JSON (list)')
    a = ap.parse_args()
    results = [analyze(j, a.window, a.low_frac) for j in a.json]
    for res in results:
        report(res)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()
