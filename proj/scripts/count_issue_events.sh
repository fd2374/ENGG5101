#!/usr/bin/env bash
# Summarize INSTRUCTION_ISSUE records in a FlashGPU-Sim log.
# Usage: scripts/count_issue_events.sh <simulation.log> [sm_id]
set -euo pipefail
log=$1
sm=${2:-0}
pat="INSTRUCTION_ISSUE - Core ${sm} - "

echo "log_bytes=$(wc -c < "$log")"
echo "issue_trace_lines_all_cores=$(grep -ac 'INSTRUCTION_ISSUE - Core ' "$log")"
echo "issue_trace_lines_sm${sm}=$(grep -ac "$pat" "$log")"
echo "issue_trace_bytes_sm${sm}=$(grep -a "$pat" "$log" | wc -c)"
echo "cycle_range_sm${sm}=$(grep -a "$pat" "$log" | awk '{c=$3; sub(":","",c); c+=0; if(min==""||c<min)min=c; if(c>max)max=c} END{print min"-"max}')"
echo "--- events (SM ${sm})"
grep -a "$pat" "$log" | grep -ao 'event=[A-Z_]*' | sort | uniq -c | sort -rn
echo "--- STALL_SCOREBOARD by prod (SM ${sm})"
grep -a "$pat" "$log" | grep -a 'event=STALL_SCOREBOARD' | grep -ao 'prod=[A-Z_]*' | sort | uniq -c | sort -rn
echo "--- event x op (SM ${sm})"
grep -a "$pat" "$log" | grep -aoE 'event=[A-Z_]+ op=[A-Z_]+' | sort | uniq -c | sort -rn
echo "--- distinct warp slots / schedulers (SM ${sm})"
echo "warps=$(grep -a "$pat" "$log" | grep -ao ' warp=[0-9]*' | sort -u | wc -l) schedulers=$(grep -a "$pat" "$log" | grep -ao 'Scheduler [0-9]*' | sort -u | tr '\n' ' ')"
