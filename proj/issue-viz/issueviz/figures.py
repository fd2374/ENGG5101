#!/usr/bin/env python3
"""Static figures for the report (matplotlib, vector PDF).

  timeline:     warp-state timeline + issue-rate track per workload
  composition:  low-issue windows vs whole run, as seen by INSTRUCTION_ISSUE
                records and by WARP_STATE warp-cycles (same five groups)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import analyze as A

# group colors: validated all-pairs subset of the reference categorical palette
GCOL = ['#257de0', '#f2a600', '#ee7fac', '#8c8c8c', '#008a17']
GNAME = ['Dependency (scoreboard)', 'Drain (exited, stores pending)', 'Barrier / async wait',
         'Other (not selected, throttle, fetch)', 'Issued']
INK = '#191919'
INK2 = '#666666'

plt.rcParams.update({
    'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.edgecolor': '#bdbdbd',
    'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
    'text.color': INK, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
})


def group_image(dense, reasons, c0, c1, ncols):
    """Dominant state group per (warp, pixel bin) over cycles [c0, c1). -1 = not resident."""
    gmap = np.array([A.R2G[r] for r in reasons], dtype=np.int16)
    nW = dense.shape[0]
    edges = np.linspace(c0, c1, ncols + 1).astype(int)
    img = np.full((nW, ncols), -1, dtype=np.int16)
    for j in range(ncols):
        a, b = edges[j], max(edges[j + 1], edges[j] + 1)
        blk = dense[:, a:b]
        for wi in range(nW):
            row = blk[wi]
            row = row[row >= 0]
            if row.size:
                cnt = np.bincount(gmap[row], minlength=5)
                img[wi, j] = 4 if cnt[4] == cnt.max() else int(cnt.argmax())
    return img


def draw_timeline(ax_is, ax_st, path, title, c_range=None, ncols=900, window=100, res=None, show_low=True):
    d, first, span, cyc, dense = A.load(path)
    ev = d['events']
    e = np.asarray(ev['e'])
    rel = cyc - first
    warps = sorted(int(w) for w in d['warp_sched'])
    sched = d['warp_sched']
    order = sorted(warps, key=lambda w: (sched[str(w)], w))
    dense = dense[order]
    c0, c1 = (0, span) if c_range is None else (c_range[0] - first, c_range[1] - first + 1)
    # issue track: issued instructions per window
    issues = np.bincount(rel[e == 0], minlength=span)[:span]
    wlen = window if c_range is None else max(10, (c1 - c0) // 120)
    nb = (c1 - c0) // wlen
    per = issues[c0:c0 + nb * wlen].reshape(nb, wlen).sum(axis=1) / wlen
    xs = first + c0 + np.arange(nb) * wlen
    ax_is.bar(xs, per, width=wlen * 0.9, align='edge', color=GCOL[4], linewidth=0)
    if show_low and res is not None and c_range is None:
        W = res['windows']
        for s in W['low_starts']:
            ax_is.axvspan(s, s + W['window'], color='#191919', alpha=0.08, linewidth=0)
    ax_is.set_xlim(first + c0, first + c1)
    ymax = max(1.0, float(np.ceil(per.max() * 2) / 2)) if per.size else 1.0
    ax_is.set_ylim(0, ymax)
    ax_is.set_yticks([0, ymax])
    ax_is.set_ylabel('IPC', rotation=0, ha='right', va='center', labelpad=4)
    ax_is.tick_params(axis='x', labelbottom=False, length=0)
    for s in ('top', 'right'):
        ax_is.spines[s].set_visible(False)
    ax_is.set_title(title, loc='left', pad=2)
    # state image
    # Drawn as vector rectangles (one per run of equal columns), not imshow: matplotlib
    # writes a few-color image as a 2/4-bit indexed PDF image, which some viewers show blank.
    img = group_image(dense, d['reasons'], c0, c1, ncols)
    colw = (c1 - c0) / ncols
    for wi in range(img.shape[0]):
        row = img[wi]
        cuts = np.flatnonzero(np.diff(row)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [row.size]))
        for g in range(5):
            runs = [(first + c0 + a * colw, (b - a) * colw + colw * 0.3)
                    for a, b in zip(starts, ends) if row[a] == g]
            if runs:
                ax_st.broken_barh(runs, (wi, 1), facecolors=GCOL[g], linewidth=0)
    ax_st.set_ylim(len(order), 0)
    # scheduler separators and labels
    ticks, labels = [], []
    prev = None
    for i, w in enumerate(order):
        s = sched[str(w)]
        if s != prev:
            if prev is not None:
                ax_st.axhline(i, color='#ffffff', linewidth=0.8)
            ticks.append(i + 0.5 if len(order) <= 8 else i + 1)
            labels.append(('w%d' % w) if len(order) <= 8 else ('sched %d' % s))
            prev = s
    if len(order) <= 8:
        ticks = [i + 0.5 for i in range(len(order))]
        labels = ['w%d (s%d)' % (w, sched[str(w)]) for w in order]
    ax_st.set_yticks(ticks)
    ax_st.set_yticklabels(labels)
    ax_st.tick_params(axis='y', length=0)
    ax_st.set_xlabel('cycle')
    for s in ('top', 'right'):
        ax_st.spines[s].set_visible(False)
    return d


def fig_timeline(va_json, gemm_json, va_res, gemm_res, out, gemm_zoom=None):
    if gemm_zoom:
        fig = plt.figure(figsize=(7.16, 4.0))
        gs = fig.add_gridspec(5, 2, height_ratios=[0.5, 2.2, 0.38, 0.5, 0.95], width_ratios=[1.35, 1],
                              hspace=0.12, wspace=0.06, left=0.075, right=0.975, top=0.90, bottom=0.085)
        a1 = fig.add_subplot(gs[0, :]); b1 = fig.add_subplot(gs[1, :], sharex=a1)
        a2 = fig.add_subplot(gs[3, 0]); b2 = fig.add_subplot(gs[4, 0], sharex=a2)
        a3 = fig.add_subplot(gs[3, 1]); b3 = fig.add_subplot(gs[4, 1], sharex=a3)
    else:
        fig = plt.figure(figsize=(7.16, 3.6))
        gs = fig.add_gridspec(5, 1, height_ratios=[0.5, 2.2, 0.38, 0.5, 0.95], hspace=0.12,
                              left=0.075, right=0.995, top=0.90, bottom=0.085)
        a1 = fig.add_subplot(gs[0]); b1 = fig.add_subplot(gs[1], sharex=a1)
        a2 = fig.add_subplot(gs[3]); b2 = fig.add_subplot(gs[4], sharex=a2)
    draw_timeline(a1, b1, va_json, '(a) vectorAdd, SM 0: 48 warp slots; shaded = lowest-issue 100-cycle windows', res=va_res)
    b1.set_xlabel('')
    draw_timeline(a2, b2, gemm_json, '(b) Triton GEMM, SM 0: one CTA of 4 warps', res=gemm_res)
    if gemm_zoom:
        draw_timeline(a3, b3, gemm_json, '(c) GEMM zoom: cycles %d-%d' % tuple(gemm_zoom), c_range=gemm_zoom, ncols=700, res=gemm_res)
        b3.set_yticklabels([])
        b3.set_xticks(range(gemm_zoom[0], gemm_zoom[1] + 1, 500))
        a3.set_ylabel('')
    handles = [Patch(color=c, label=n) for c, n in zip(GCOL, GNAME)] + [Patch(facecolor='#ffffff', edgecolor='#bdbdbd', label='not resident')]
    fig.legend(handles=handles, loc='upper center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.0, handleheight=0.8, columnspacing=0.8, handletextpad=0.4, fontsize=6.2)
    fig.savefig(out)
    plt.close(fig)


def issue_view_groups(labels):
    """Map INSTRUCTION_ISSUE stall-record labels to the nominal state group they claim."""
    g = np.zeros(5)
    for k, n in labels.items():
        if k.startswith('SB/'):
            g[0] += n
        elif k == 'READY_NO_ISSUE':
            g[3] += n
        elif k == 'ISSUE':
            g[4] += n
    return g


def fig_composition(results, out):
    rows = []
    for res in results:
        W = res['windows']
        nm = res['name']
        for tag, lab in (('all', 'whole run'), ('low', 'low-issue')):
            s = W['states_' + tag]
            gs = np.array([s['groups'].get(A.GROUPS[i], 0) for i in range(5)], float)
            ev = issue_view_groups(W['events_' + tag]['labels'])
            rows.append(('%s, %s' % (nm, lab), ev / max(ev.sum(), 1), gs / max(gs.sum(), 1)))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.965, top=0.74, bottom=0.17, wspace=0.16)
    ylabels = [r[0] for r in rows]
    y = np.arange(len(rows))[::-1]
    for ax, idx, ttl in ((axes[0], 1, 'INSTRUCTION_ISSUE\n(stall records)'), (axes[1], 2, 'WARP_STATE\n(warp-cycles)')):
        for yi, r in zip(y, rows):
            left = 0.0
            for g in range(5):
                wv = r[idx][g]
                if wv > 0:
                    ax.barh(yi, wv, left=left, height=0.62, color=GCOL[g], edgecolor='#ffffff', linewidth=0.6)
                    if wv >= 0.12:
                        ax.text(left + wv / 2, yi, '%d' % round(100 * wv), ha='center', va='center',
                                fontsize=5.8, color='#ffffff' if g in (0, 4) else INK)
                left += wv
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '50', '100'])
        ax.set_xlabel('share (%)', labelpad=1)
        ax.set_title(ttl, fontsize=6.8, pad=2)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ylabels, fontsize=6.2)
    handles = [Patch(color=c, label=n.split(' (')[0]) for c, n in zip(GCOL, GNAME)]
    fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=0.9, handleheight=0.7, columnspacing=0.6, handletextpad=0.4, fontsize=5.8)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--va', required=True)
    ap.add_argument('--gemm', required=True)
    ap.add_argument('--results', required=True, help='analyze.py -o output (list: va, gemm)')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--gemm-zoom', default=None, help='LO:HI cycles for the GEMM zoom panel')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    with open(a.results) as f:
        res = json.load(f)
    zoom = [int(x) for x in a.gemm_zoom.split(':')] if a.gemm_zoom else None
    fig_timeline(a.va, a.gemm, res[0], res[1], os.path.join(a.outdir, 'timeline.pdf'), zoom)
    fig_composition(res, os.path.join(a.outdir, 'composition.pdf'))
    print('figures written to', a.outdir)


if __name__ == '__main__':
    main()
