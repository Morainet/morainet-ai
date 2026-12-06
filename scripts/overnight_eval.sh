#!/usr/bin/env bash
# Run the framework eval suite until the clock says stop.
#
#   scripts/overnight_eval.sh            # 8 hours, default suite, scripted provider
#   scripts/overnight_eval.sh 2          # 2 hours
#   PROVIDER=ollama:qwen2.5:3b scripts/overnight_eval.sh 6
#
# Reports land in evals/reports/, one summary line per suite pass lands in
# evals/history.jsonl, and the console log is tee'd to evals/overnight.log.
set -euo pipefail

HOURS="${1:-8}"
PROVIDER="${PROVIDER:-scripted}"
OUT="${OUT:-evals/reports}"
HISTORY="${HISTORY:-evals/history.jsonl}"
LOG="${LOG:-evals/overnight.log}"

MINUTES="$(awk "BEGIN{printf \"%.0f\", $HOURS * 60}")"
PY="${PYTHON:-python}"

mkdir -p "$OUT" "$(dirname "$HISTORY")" "$(dirname "$LOG")"

echo "eval harness: ${HOURS}h (${MINUTES}m) cap, provider=${PROVIDER}"
echo "  reports -> ${OUT}"
echo "  history -> ${HISTORY}"

"$PY" -m morainet.cli.main eval run \
  --repeat 100000 \
  --minutes "$MINUTES" \
  --checkpoint-every 10 \
  --provider "$PROVIDER" \
  --out "$OUT" \
  --history "$HISTORY" \
  2>&1 | tee -a "$LOG"
