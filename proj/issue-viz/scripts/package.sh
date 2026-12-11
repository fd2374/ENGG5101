#!/usr/bin/env bash
# Collect results and build the submission folder (report PDF + code zip).
set -eo pipefail
PROJ=/mnt/c/Users/user/Desktop/ENGG5101/proj
OUT=${1:-/root/engg/out/final}
BENCH=${2:-/root/engg/runs/bench}
R=$PROJ/issue-viz/results
mkdir -p "$R" "$PROJ/submission"
cp "$OUT"/analysis.txt "$OUT"/analysis_mio0.txt "$OUT"/results.json "$OUT"/results_mio0.json \
   "$OUT"/validate_allsm_*.json "$OUT"/grep_counts.txt "$OUT"/timeline_*.html "$R/"
cp "$BENCH/bench_results.txt" "$R/"
python3 "$PROJ/issue-viz/issueviz/summarize_bench.py" "$BENCH/bench_results.txt" > "$R/bench_summary.txt"
cd "$PROJ/issue-viz" && cd "$PROJ/issue-viz/issueviz" && rm -rf __pycache__
cp "$PROJ/report/main.pdf" "$PROJ/submission/ENGG5101_Group5_Report.pdf"
cd "$PROJ"
rm -f submission/ENGG5101_Group5_Code.zip
python3 - <<'EOF'
import os, zipfile
base = '/mnt/c/Users/user/Desktop/ENGG5101/proj'
with zipfile.ZipFile(os.path.join(base, 'submission', 'ENGG5101_Group5_Code.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
    for top in ('issue-viz', 'report'):
        for root, dirs, files in os.walk(os.path.join(base, top)):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for f in files:
                if top == 'report' and f.split('.')[-1] in ('aux', 'log', 'blg', 'out', 'fls', 'fdb_latexmk', 'bbl'):
                    continue
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, base))
print('zip written')
EOF
ls -la "$PROJ/submission"
